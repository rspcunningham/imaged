"""Local counterfactuals on fitted July objects, without refitting a model.

Each target box is treated separately. Project its complex field on a constant,
sine and cosine at the expected spatial frequency, using a separable cosine
taper. Attenuate that component inside the box. A separate control uses exactly
the same box and the perpendicular wavevector. Repeated probes of the white
reference region use matching box sizes and the original wavevector. The fit to each withheld LED
uses a separate calibration region far from all query boxes.

The forward calculation uses a full pupil-filtered FFT and a small direct
Fourier transform for each local change. No PyTorch code is used here.
"""
import argparse
import csv
import json
import sys
from pathlib import Path
import numpy as np
from scipy.fft import fft2, ifft2
from scipy.ndimage import maximum_filter

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "imaged-heldout"))
from score import calibrate, amplitude

S, N = 4, 224
M = S*N
TOP, LEFT = 248, 400


def patch_params(roi, pitch, pupil_indices):
    r = roi['rect']
    y0, y1 = r['y0']-TOP, r['y1']-TOP
    x0, x1 = r['x0']-LEFT, r['x1']-LEFT
    assert 0 <= y0 < y1 <= N and 0 <= x0 < x1 <= N
    query = np.s_[y0:y1, x0:x1]
    block = np.s_[S*y0:S*y1, S*x0:S*x1]
    y = np.arange(S*y0, S*y1)
    x = np.arange(S*x0, S*x1)
    # Coordinate offsets do not affect the fitted sinusoid because both
    # quadratures are included. The taper smoothly goes to 0 at the edges.
    w = np.hanning(len(y))[:, None] * np.hanning(len(x))[None, :]
    freq = 2 ** (roi['group'] + (roi['element']-1)/6)
    phi = 2*np.pi*pitch*freq/S
    fy = np.exp(-2j*np.pi/M * np.outer(pupil_indices, y))
    fx = np.exp(-2j*np.pi/M * np.outer(pupil_indices, x))
    bases = {}
    for orientation,axis in [('X',x[None,:]), ('Y',y[:,None])]:
        phase = np.broadcast_to(axis, w.shape).ravel()*phi
        X = np.stack([np.ones(phase.shape),np.cos(phase),np.sin(phase)],axis=1)
        bases[orientation] = X
    return dict(roi=roi, block=block, query=query, w=w, fx=fx, fy=fy, y=y, x=x, bases=bases)


def white_box(roi, white, pitch, k):
    # Use the same box dimensions, centered on the white reference.
    r = roi['rect']
    new = {}
    for axis in ['x','y']:
        size = r[axis+'1'] - r[axis+'0']
        center = (white[axis+'0'] + white[axis+'1']) // 2
        new[axis+'0'] = center - size//2
        new[axis+'1'] = center - size//2 + size
        assert white[axis+'0'] <= new[axis+'0'] < new[axis+'1'] <= white[axis+'1']
    b = patch_params(dict(roi,rect=new),pitch,k)
    b['is_blank'] = True
    return b


def prepare_counterfactuals(box, obj):
    local = obj[box['block']]
    w = box['w'].ravel()
    for orientation, X in box['bases'].items():
        if box.get('is_blank') and orientation != box['roi']['orientation']:
            continue
        coef = np.linalg.solve(X.T @ (w[:,None]*X), X.T @ (w*local.ravel()))
        wave = X[:,1:] @ coef[1:]
        wave -= np.average(wave, weights=w)
        component = (w*wave).reshape(local.shape)
        for label,factor in [('half',0.5),('full',1.0),('boost',-0.5)]:
            choice = 'aligned' if orientation==box['roi']['orientation'] else 'perpendicular'
            if box.get('is_blank'):
                choice = 'white'
            modified = local - factor*component
            modified /= np.maximum(1., np.abs(modified))
            yield choice,label,modified-local


def block_intensity(field):
    ny, nx = field.shape
    return (np.abs(field)**2).reshape(ny//S,S,nx//S,S).mean(axis=(1,3))


def analyze(folder, geometry, template, out, planted=False):
    meta = json.loads((folder.parent/'views.json').read_text())
    names = meta['withhold']
    caps = {c['filename']:c for c in geometry['captures']}
    pitch = geometry['sensor_pixel_size']/geometry['magnification']
    obj = np.load(folder/'object.npy').astype('complex128')
    pupil = np.load(folder/'parameters.npz')['pupil_window'].astype('complex128')
    width = pupil.shape[-1]//2
    k = np.r_[0:width, -width:0]
    boxes = [patch_params(r,pitch*1000,k) for r in template['bar_rois'] if r['group'] in (8,9)]
    boxes += [white_box(b['roi'],template['normalization_rois']['white'],pitch*1000,k)
              for b in boxes]
    # Use only disjoint pixels for gain and offset. The border is also excluded.
    used = np.zeros((N,N),dtype=bool)
    for box in boxes:
        used[box['query']] = True
        box['deltas'] = list(prepare_counterfactuals(box,obj))
    if planted:
        # Transfer exactly the source field difference after clipping at
        # the source. Apply the same unit amplitude bound at the destination.
        half = len(boxes)//2
        for src, dst in zip(boxes[:half], boxes[half:], strict=True):
            component = next(-d for o, a, d in src['deltas'] if o=='aligned' and a=='full')
            bg = obj[dst['block']]
            dst['deltas'] = []
            for label, factor in [('plus',1.), ('minus',-1.)]:
                mod = bg + factor*component
                mod /= np.maximum(1., np.abs(mod))
                dst['deltas'].append(('injected',label,mod-bg))
        boxes = boxes[half:]
    support = ~maximum_filter(used, size=25,mode='constant',cval=True)
    assert support.sum()>10000
    held = np.load(folder.parent/'held.npy').astype('float64')
    saved = np.load(folder/'pred.npy').astype('float64')
    coord = np.arange(M)
    rows = []
    checks = []
    max_delta_error=0.
    for idx,name in enumerate(names):
        c=caps[name]
        p=c['led_positions'][0]
        shift = np.array([p['x'],p['y'],p['z']])
        # Match the stored frequency vector's single precision.
        kx,ky = ((shift[:2]/np.linalg.norm(shift)*pitch/c['wavelength']).astype('float32').astype('float64'))/S
        ex = np.exp(2j*np.pi*kx*coord)
        ey = np.exp(2j*np.pi*ky*coord)
        spectrum = fft2(obj*ey[:,None]*ex[None,:])
        field_ft = spectrum[np.ix_(k,k)]*pupil
        full = np.zeros_like(obj)
        full[np.ix_(k,k)] = field_ft
        field = ifft2(full)
        pred = block_intensity(field)
        ref = saved[idx]
        rmse = np.sqrt(np.mean((pred-ref)**2)/np.mean(ref**2))
        checks.append(rmse)
        if rmse>1e-4:
            raise ValueError(f'Forward model mismatch on {name}: {rmse}')
        gain,offset = calibrate(pred[support], held[idx][support],True)
        for b in boxes:
            r=b['roi']
            oldfield=field[b['block']]
            ref_amp=amplitude(held[idx][b['query']])
            base=amplitude(gain*pred[b['query']]+offset)
            err = np.mean((base-ref_amp)**2)
            fy,fx=b['fy'],b['fx']
            shift_roi = ey[b['y'],None]*ex[None,b['x']]
            # Linear propagation of each local perturbation through the fitted
            # pupil, then nonlinear intensity formation and pixel averaging.
            for orient,label,delta in b['deltas']:
                update = (fy @ (delta*shift_roi) @ fx.T)*pupil
                change = fy.conj().T @ update @ fx.conj() / (M*M)
                updated = block_intensity(oldfield+change)
                if idx == 0 and b is boxes[0] and ((orient == 'aligned' and label=='full') or (planted and label=='plus')):
                    test = obj.copy()
                    test[b['block']] += delta
                    test_ft = fft2(test*ey[:,None]*ex[None,:])
                    check = np.zeros_like(test)
                    check[np.ix_(k,k)] = test_ft[np.ix_(k,k)] * pupil
                    reference = block_intensity(ifft2(check))[b['query']]
                    max_delta_error = float(np.max(np.abs(reference - updated)))
                    assert max_delta_error < 1.e-9
                after = amplitude(gain*updated+offset)
                after_mse=np.mean((after-ref_amp)**2)
                rows.append(dict(fold=meta['fold'], mode=folder.name, view=name,
                                 led_ring=int(name[4:6]), group=r['group'], element=r['element'],
                                 orientation=r['orientation'], perturbation=orient, amount=label,
                                 before=err, after=after_mse, delta=after_mse-err,
                                 predicted_shift=np.mean((after-base)**2), gain=gain,offset=offset))
    with out.open('w', newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    report = dict(fold=meta['fold'],model=folder.name,views=len(checks),
                  max_relative_rmse=max(checks), direct_check=max_delta_error, support_pixels=int(support.sum()))
    out.with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=ROOT.parent/'imaged-heldout'/'results')
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--template',type=Path,required=True)
    parser.add_argument('--out',type=Path,default=ROOT/'probes')
    parser.add_argument('--planted',action='store_true',help='Add a bar component in the white patch.')
    args=parser.parse_args()
    if args.planted:
        args.out=args.out.parent/'planted'
    template=json.loads(args.template.read_text())
    geometry=json.loads(args.manifest.read_text())
    args.out.mkdir(exist_ok=True,parents=True)
    for marker in sorted(args.results.glob('fold*/*/fit.json')):
        folder=marker.parent
        out=args.out/(folder.parent.name+'_'+folder.name+'.csv')
        if out.with_suffix('.json').is_file():
            continue
        analyze(folder,geometry,template,out,args.planted)

if __name__=='__main__':
    main()
