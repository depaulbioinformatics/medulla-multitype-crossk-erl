"""Multiple-testing, envelope, radius, and directional-coverage summaries."""
from __future__ import annotations

import json
import numpy as np
from scipy.spatial import cKDTree


def adjust_pvalues(pvalues, method="bh", alpha=.05):
    """Explicit reverse-loop BH/BY, preserving input order; reject invalid p."""
    p = np.asarray(pvalues, float)
    if p.ndim != 1 or not np.isfinite(p).all() or np.any((p<0)|(p>1)):
        raise ValueError("p-values must be a finite 1D vector in [0,1]")
    if method not in ("bh", "by") or not 0<alpha<1:
        raise ValueError("invalid method or alpha")
    m=len(p)
    if not m:
        return np.array([]), np.array([],bool), 0
    harmonic = sum(1/j for j in range(1,m+1)) if method=="by" else 1.
    order=np.argsort(p,kind="stable")
    sorted_p=p[order]
    adjusted=np.empty(m)
    running=1.
    k=0
    for i in range(m-1,-1,-1):
        running=min(running,sorted_p[i]*m*harmonic/(i+1))
        adjusted[order[i]]=running
        if not k and sorted_p[i]<=alpha*(i+1)/(m*harmonic):
            k=i+1
    rejection=np.zeros(m,bool)
    rejection[order[:k]]=True
    return adjusted,rejection,k


def corrected_saved_envelope(observed, lower, upper, p_upper, n_curves=1000, alpha=.05):
    """Include the observed curve in stored global bounds when its rank is retained.

    Retained rank positions are floor(alpha*N)+1..N. A tied observed group is
    retained iff its rightmost rank exceeds floor(alpha*N). Existing bands
    already contain every retained simulation; this function only checks
    whether the observed curve also belongs in the displayed bounds.
    """
    if not np.isclose(alpha*n_curves,round(alpha*n_curves),atol=1e-10):
        raise ValueError("Reconstruction audited only for integer alpha*N")
    if round(p_upper*n_curves)>round(alpha*n_curves):
        return np.minimum(lower,observed),np.maximum(upper,observed)
    return np.asarray(lower).copy(),np.asarray(upper).copy()


def sign_class(value,tolerance=1e-8):
    return "near_zero" if abs(value)<=tolerance else ("positive" if value>0 else "negative")


def radius_summary(curve,radii,tolerance=1e-8):
    y=np.asarray(curve,float)
    r=np.asarray(radii,float)
    if y.shape!=(20,) or r.shape!=(20,) or not np.isfinite(y).all() or not np.all(np.diff(r)>0):
        raise ValueError("Need 20 finite values and increasing radii")
    small,full,large=float(y[:10].mean()),float(y.mean()),float(y[10:].mean())
    signs=np.where(abs(y)<=tolerance,0,np.sign(y)).astype(int)
    nonzero=np.flatnonzero(signs)
    crossings=[]
    for left,right in zip(nonzero[:-1],nonzero[1:]):
        if signs[left]!=signs[right]:
            # Direct linear interpolation is only a descriptive grid estimate.
            estimated=float(r[left]-y[left]*(r[right]-r[left])/(y[right]-y[left])) if right==left+1 else float(np.mean(r[left+1:right]))
            crossings.append(dict(left_index=int(left),right_index=int(right),left_radius=float(r[left]),
                right_radius=float(r[right]),estimated_radius=estimated,zero_band_bridge=bool(right>left+1),
                direction="negative_to_positive" if signs[left]<0 else "positive_to_negative"))
    return dict(mean_small=small,mean_full=full,mean_large=large,sign_small=sign_class(small,tolerance),
        sign_full=sign_class(full,tolerance),sign_large=sign_class(large,tolerance),
        transition=f"{sign_class(small,tolerance)}_to_{sign_class(full,tolerance)}",
        crossing_count=len(crossings),first_crossing_radius=crossings[0]["estimated_radius"] if crossings else np.nan,
        near_zero_grid_values=int((signs==0).sum()),crossings_json=json.dumps(crossings))


def directional_coverage(a,b,proximity_radii):
    """Fractions with a target neighbour within each radius, in both directions."""
    a,b=np.asarray(a,float),np.asarray(b,float)
    da=cKDTree(b).query(a,k=1)[0]
    db=cKDTree(a).query(b,k=1)[0]
    result=dict(min_cross_distance=float(da.min()),median_A_to_B=float(np.median(da)),
        median_B_to_A=float(np.median(db)),mean_A_to_B=float(da.mean()),mean_B_to_A=float(db.mean()))
    for i,r in enumerate(proximity_radii):
        pa,pb=float(np.mean(da<=r)),float(np.mean(db<=r))
        result.update({f"proximity_A_to_B_r{i}":pa,f"proximity_B_to_A_r{i}":pb,
                       f"proximity_min_r{i}":min(pa,pb),f"proximity_asymmetry_r{i}":abs(pa-pb)})
    return result
