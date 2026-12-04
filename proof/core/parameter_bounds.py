"""Deterministic training-data parameter enclosures; never used to rank candidates.

The inferred chart, lag order, table support or guard partition stays explicit.
An outer interval can contain incompatible points. A contradiction excludes
parameters in the stated chart for that training design, not a mechanism family.
"""

import numpy as np


def linear_enclosure(x,y,bound,uncertain_columns):
    """Bound all feasible coefficient columns, allowing errors in both X and Y.

    If Y+F=(X+D)B, then ||X b-y||₂ ≤ gamma+eta||b||₂ for each
    column, with gamma=bound*sqrt(n) and eta bounding ||D||₂ by its
    Frobenius norm. Intercept columns have zero uncertainty. For full column
    rank X, apply X† to get b-bhat and a self-consistent upper bound on ||b||.
    Measured orthogonal residuals larger than this bound certify infeasibility.
    Dropping consistency between repeated readings only enlarges the feasible set.
    """
    n,p = x.shape
    if not n:
        return {"status":"unobserved","rows":0,"bounds":[None,None],
                "reason":"No observed row restricts the coefficients in this block."}
    u,s,vt = np.linalg.svd(x,full_matrices=n < p)
    tolerance = 32*np.finfo(float).eps*max(n,p)*max(float(s[0]),1.)
    rank = int(np.sum(s>tolerance))
    measured_min = float(s[-1]) if len(s) == p else 0.
    gamma = bound*np.sqrt(n)
    eta = bound*np.sqrt(n*uncertain_columns)
    result = {"rows":n,"columns":p,"rank":rank,"least_measured_singular_value":measured_min,
              "input_error_spectral_upper":float(eta),"output_error_l2_upper":float(gamma)}
    if rank < p or measured_min <= eta+tolerance:
        # A small positive singular value is not an exact null direction.
        # In this case we explicitly withhold finite bounds. This is distinct
        # from a proof that all such directions are unbounded in the real system.
        weak = list(np.flatnonzero(s <= eta+tolerance))+list(range(len(s),p))
        result.update(status="no_finite_enclosure",bounds=[None,None],weak_directions=vt[weak].tolist(),
                      exact_measured_nullity=p-rank,
                      reason="No positive lower singular bound survives the sensor allowance. "
                             "The rank-deficient measured design admits free null components in its linear relaxation.")
        return result
    pinv = (vt.T/s) @ u.T
    center = pinv @ y
    # Use a slightly reduced denominator and enlarged residual tolerance to
    # avoid treating floating arithmetic at the boundary as a contradiction.
    s_lower = measured_min-tolerance
    bnorm = (np.linalg.norm(center,axis=0)+gamma/s_lower)/(1-eta/s_lower)
    bnorm_y = (np.linalg.norm(y,axis=0)+gamma)/(s_lower-eta)
    bnorm = np.minimum(bnorm,bnorm_y)
    residual = np.linalg.norm(y-x@center,axis=0)
    perturb = gamma+eta*bnorm
    slack = tolerance*(1+np.linalg.norm(y,axis=0)+bnorm)
    inconsistent = np.flatnonzero(residual > perturb+slack)
    result.update(measured_ls_residual_l2=residual.tolist(),feasible_residual_upper=perturb.tolist(),
                  incompatible_outputs=inconsistent.tolist())
    if len(inconsistent):
        result["status"] = "certified_empty_in_chart"
        return result
    radii = np.linalg.norm(pinv,axis=1)[:,None]*(perturb+slack)+slack
    result.update(status="outer_enclosure",lower=(center-radii).tolist(),upper=(center+radii).tolist(),
                  reason="Elementwise outer bounds for every feasible coefficient; joint feasibility is unverified.")
    return result


def bit_table_evidence(train,structure,bound):
    valid = train["mask"].all(axis=-1)
    x,y = train["obs"][valid],train["targets"][valid]
    acts = train["ops"][...,0][valid]
    mid = (np.asarray(structure["code_low"])+np.asarray(structure["code_high"]))/2
    obs = np.vstack([x,y])
    rules = structure["rules"]
    active = sorted({j for r in rules.values() for j in r["joint_reads"]+r["writes"]})
    codebooks = {}
    inconsistent_levels = set()
    for j in active:
        col = obs[:,j]
        levels = []
        for side in (col<=mid[j],col>mid[j]):
            if not np.any(side):
                levels.append({"status":"unobserved","interval":[None,None]})
                continue
            low,hi = float(max(col[side])-bound),float(min(col[side])+bound)
            if low > hi+1e-12:
                inconsistent_levels.add(j)
                levels.append({"status":"empty","observed_range":list(map(float,[min(col[side]),max(col[side])]))})
            else:
                levels.append({"status":"outer_enclosure","interval":[min(low,hi),max(low,hi)]})
        codebooks[str(j)] = levels
    actions = {}
    for key,r in rules.items():
        keep = acts == int(key)
        reads,writes = r["joint_reads"],r["writes"]
        xs,ys = x[keep],y[keep]
        copied = np.setdiff1d(range(x.shape[-1]),writes)
        copy_gap = float(np.max(abs(xs[:,copied]-ys[:,copied]))) if len(copied) else 0.
        codes = ((xs[:,reads]>mid[reads]).astype(int) @ (2**np.arange(len(reads),dtype=int)))
        table, conflicts = [], []
        for code in range(2**len(reads)):
            sample = ys[codes==code]
            options = []
            for j in writes:
                observed = np.unique(sample[:,j]>mid[j])
                choices = ([0,1] if not len(sample) else [int(observed[0])] if len(observed)==1 else [])
                if not choices:
                    conflicts.append([code,j])
                options.append(choices)
            table.append({"input_bits_little_endian":[(code>>i)&1 for i in range(len(reads))],
                          "observations":len(sample),"allowed_bits_each_write":options})
        empty = bool(copy_gap>2*bound+1e-12 or conflicts or inconsistent_levels & set(reads+writes))
        actions[key] = {"status":"certified_empty_in_chart" if empty else "conditional_table",
                        "ordered_reads":reads,"ordered_writes":writes,"cells":table,
                        "maximum_copied_coordinate_change":copy_gap,"copy_noise_allowance":2*bound,
                        "conflicting_code_and_write":conflicts,"missing_cells":int(sum(v["observations"]==0 for v in table))}
    return {"type":"binary_table","scope":"Fixed learned code partition, read set and write set. "
            "Each unseen input pattern permits either bit at every written coordinate.",
            "codebook_intersections":codebooks,"actions":actions}


def parameter_evidence(candidate,structure,train,bound):
    if not np.isfinite(bound) or bound<0:
        raise ValueError("invalid public sensor bound")
    if candidate=="B3":
        return bit_table_evidence(train,structure,bound)
    lag = structure["order"] if candidate=="B1" else 2 if candidate=="B5" else 1
    x,y = train["obs"],train["targets"]
    valid = train["mask"].all(axis=-1)
    first = lag-1
    blocks = [x[:,first:]]
    labels = [f"current_{i}" for i in range(x.shape[-1])]
    keep = valid[:,first:].copy()
    if lag==2:
        if x.shape[1]<2:
            return {"type":"linear","status":"unobserved","reason":"There are no consecutive public training observations."}
        blocks.append(x[:,:-1])
        labels.extend(f"previous_{i}" for i in range(x.shape[-1]))
        keep &= valid[:,:-1]
    uncertain = len(labels)
    if candidate!="B2":
        blocks.append(np.ones((*blocks[0].shape[:2],1)))
        labels.append("intercept")
    features = np.concatenate(blocks,axis=-1)[keep]
    targets = y[:,first:][keep]
    acts = train["ops"][:,first:,0][keep]
    result = {"type":"linear","lag_order":lag,"input_coefficients":labels,"output_coordinates":list(range(y.shape[-1])),
              "sensor_halfwidth":bound,"actions":{},"scope":"Fixed public chart and fitted lag order. "
              "Rows of each bounds matrix follow input_coefficients; columns follow output_coordinates."}
    guard = None
    if candidate=="B4":
        guard = structure.get("threshold")
        if guard is None:
            result["guard"] = {"status":"unknown","outer_interval":[None,None],"reason":
                               "For the coincident-arm fit every threshold yields its same training predictions."}
        else:
            below,above = features[:,0]<guard,features[:,0]>=guard
            lo = float(np.max(features[below,0])-bound) if np.any(below) else None
            hi = float(np.min(features[above,0])+bound) if np.any(above) else None
            result["guard"] = {"status":"conditional_outer_enclosure","outer_interval":[lo,hi],
                               "reason":"Conditional on the fitted split assigning each training observation to the correct side. "
                                        "Other feasible assignments may shift the threshold."}
    for a in np.unique(acts):
        rows = acts==a
        if guard is None:
            result["actions"][str(int(a))] = linear_enclosure(features[rows],targets[rows],bound,uncertain)
        else:
            arms = {}
            for name,side in (("left",features[:,0]<guard),("right",features[:,0]>=guard)):
                cells = rows & side
                arms[name] = linear_enclosure(features[cells],targets[cells],bound,uncertain)
            result["actions"][str(int(a))] = arms
    return result
