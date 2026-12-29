"""Read-only live replay of Notebook 08 for one selected demand environment.
Original computational functions retained; no experimental exports are written.
"""
from pathlib import Path
import hashlib, json, copy, random, time
from threading import Lock
import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.stats import norm
from deap import base, creator, tools

_LOCK = Lock()

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()

CONDITIONS = {"independent", "correlated", "adverse", "correlated_adverse"}


def probability(value, label):
    if not np.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"Invalid {label}: {value}")
    return float(value)


def risk_limit(limit=None, operational=False):
    key = "operational_risk_limit" if operational else "internal_risk_limit"
    return probability(SETTINGS[key] if limit is None else limit, key)


def validate_probabilities(values):
    q = np.asarray(values, dtype=float)
    if q.shape != (N,) or not np.isfinite(q).all() or np.any((q < 0) | (q > 1)):
        raise ValueError("Invalid candidate arrival probabilities")
    return q


def capacity_matrix(values):
    a = np.asarray(values)
    if a.ndim != 2 or not np.isfinite(a).all() or np.any(a < 0) or not np.equal(a, np.floor(a)).all():
        raise ValueError("Capacity must be a nonnegative integer matrix")
    return a.astype(np.int64)


def validate_environment(env):
    k, b, c = (capacity_matrix(env[key]) for key in
               ("available_capacity", "committed_occupancy", "physical_capacity"))
    if k.shape != b.shape or k.shape != c.shape or k.shape[1] != OCCUPANCY.shape[1]:
        raise ValueError("Capacity dimensions are inconsistent")
    if not np.array_equal(k + b, c) or c.sum() <= 0:
        raise ValueError("Invalid physical capacity identity")
    if not np.isin(ROOM_INDEX, np.arange(k.shape[0])).all():
        raise ValueError("Invalid room indices")
    return k


def validate_samples(samples):
    if samples is None or set(samples) != CONDITIONS:
        raise ValueError("All four uncertainty conditions are required")


def validate_finance():
    probability(SETTINGS["operating_cost_ratio"], "operating cost ratio")
    cost = SETTINGS["relocation_cost_ratio"]
    if not np.isfinite(cost) or cost < 0:
        raise ValueError("Invalid relocation cost ratio")
    if ROOM_INDEXEVENUE.shape != (N,) or not np.isfinite(ROOM_INDEXEVENUE).all() or np.any(ROOM_INDEXEVENUE < 0):
        raise ValueError("Invalid reservation revenue")


def evaluate(x, name, scenarios, limit=None, details=False):
    x, z = np.asarray(x), np.asarray(scenarios)
    limit = risk_limit(limit)
    if x.shape != (N,) or not np.isin(x, [0, 1]).all():
        raise ValueError("Invalid binary chromosome")
    if z.ndim != 2 or z.shape[1] != N or len(z) == 0 or not np.isin(z, [0, 1]).all():
        raise ValueError("Invalid binary scenario matrix")
    validate_finance()
    env = ENVIRONMENTS[name]
    K = validate_environment(env)
    remaining = np.broadcast_to(K, (len(z), *K.shape)).copy()
    demand = z.astype(bool) & x.astype(bool)
    accommodated = np.zeros_like(demand)

    for i in PRIORITY:
        if not x[i]:
            continue
        r, nights = ROOM_INDEX[i], NIGHTS[i]
        take = demand[:, i] & (remaining[:, r, nights] > 0).all(axis=1)
        accommodated[:, i] = take
        remaining[:, r, nights] -= take[:, None]

    relocated = demand & ~accommodated
    used = K - remaining
    revenue = (accommodated * ROOM_INDEXEVENUE).sum(axis=1)
    operating = revenue * SETTINGS['operating_cost_ratio']
    relocation = (relocated * ROOM_INDEXEVENUE).sum(axis=1) * SETTINGS['relocation_cost_ratio']
    profit = revenue - operating - relocation
    events = relocated.any(axis=1)
    risk = float(events.mean())
    occupancy = (used.sum(axis=(1, 2)) + env['committed_occupancy'].sum()) / env['physical_capacity'].sum()

    m = dict(accepted=int(x.sum()), rejected=int(N-x.sum()),
             mean_showing=float(demand.sum(axis=1).mean()),
             mean_cancelled=float(x.sum()-demand.sum(axis=1).mean()),
             mean_accommodated=float(accommodated.sum(axis=1).mean()),
             mean_relocated=float(relocated.sum(axis=1).mean()),
             mean_revenue=float(revenue.mean()), mean_operating_cost=float(operating.mean()),
             mean_relocation_cost=float(relocation.mean()), mean_profit=float(profit.mean()),
             relocation_events=int(events.sum()), relocation_probability=risk,
             mean_occupancy_rate=float(occupancy.mean()), feasible=bool(risk <= limit+1e-12))
    return (m, dict(accommodated=accommodated, relocated=relocated, used=used,
                    profit=profit, events=events)) if details else m
def fitness(m, limit=None):
    limit = risk_limit(limit)
    risk = m['relocation_probability']
    return (int(risk <= limit+1e-12), -max(0., risk-limit), m['mean_profit'])

if not hasattr(creator, 'RobustFitness'):
    creator.create('RobustFitness', base.Fitness, weights=(1.,1.,1.))
if not hasattr(creator, 'RobustIndividual'):
    creator.create('RobustIndividual', list, fitness=creator.RobustFitness)


def run_ga(name, seed, population_size=None, generations=None, samples=None):
    cfg = SETTINGS
    population_size = cfg['population_size'] if population_size is None else population_size
    generations = cfg['generations'] if generations is None else generations
    if not isinstance(population_size, (int, np.integer)) or population_size < max(3, cfg['elite_count'] + 1):
        raise ValueError("Invalid population size")
    if not isinstance(generations, (int, np.integer)) or generations < 0:
        raise ValueError("Invalid generation count")
    validate_samples(samples)
    state = random.getstate()
    random.seed(seed)
    start = time.perf_counter()
    cache, history = {}, []
    requests = 0
    tb = base.Toolbox()
    tb.register('select', tools.selTournament, tournsize=cfg['tournament_size'])
    tb.register('mate', tools.cxTwoPoint)
    tb.register('mutate', tools.mutFlipBit, indpb=cfg['gene_mutation_probability'])

    def assess(pop):
        nonlocal requests
        for ind in pop:
            if not ind.fitness.valid:
                requests += 1
                key = tuple(ind)
                if key not in cache:
                    cache[key] = robust_metrics(key, name, samples)
                ind.fitness.values = fitness(cache[key])

    try:
        initial = [ENVIRONMENTS[name]['conservative_chromosome'].tolist(), [1]*N, [0]*N]
        initial += [[random.randint(0,1) for _ in range(N)] for _ in range(population_size-3)]
        pop = [creator.RobustIndividual(x) for x in initial]
        assess(pop)
        previous = None

        for generation in range(generations+1):
            best = tools.selBest(pop, 1)[0]
            f = tuple(best.fitness.values)
            assert previous is None or f >= previous
            previous = f
            m = cache[tuple(best)]
            history.append(dict(instance=name, seed=seed, generation=generation,
                                profit=m['mean_profit'], risk=m['relocation_probability']))
            if generation == generations:
                break
            elites = list(map(tb.clone, tools.selBest(pop, cfg['elite_count'])))
            children = list(map(tb.clone, tb.select(pop, population_size-len(elites))))
            for a,b in zip(children[::2], children[1::2]):
                if random.random() < cfg['crossover_probability']:
                    tb.mate(a,b)
                    del a.fitness.values, b.fitness.values
            for child in children:
                if random.random() < cfg['mutation_probability']:
                    tb.mutate(child)
                    del child.fitness.values
            assess(children)
            pop = elites + children
        assert m['feasible'] and np.isin(best,[0,1]).all()
        return dict(instance=name, seed=seed, chromosome=list(best), metrics=m,
                    fitness=list(f), history=history, unique_evaluations=len(cache),
                    cache_hits=requests-len(cache), evaluation_requests=requests,
                    runtime_seconds=time.perf_counter()-start)
    finally:
        random.setstate(state)
def configure(root, cfg):
    global SETTINGS, ENVIRONMENTS, OCCUPANCY, ROOM_INDEX, PRIORITY, ROOM_INDEXEVENUE, N, NIGHTS, candidate_probabilities
    root = Path(root)
    SETTINGS = dict(cfg)
    risk_limit()
    risk_limit(operational=True)
    if risk_limit() > risk_limit(operational=True):
        raise ValueError("Internal risk limit exceeds operational limit")
    folder = root / 'results/optimization'
    data = json.loads((folder/'optimization_instances.json').read_text())
    c = pd.read_csv(folder/'optimization_candidates.csv').set_index('record_id').loc[data['candidate_record_order']]
    OCCUPANCY = np.asarray(data['candidate_occupancy_matrix'])
    ROOM_INDEX = np.asarray(data['candidate_room_indices'])
    if OCCUPANCY.shape != (len(c), cfg['planning_horizon']) or not np.isin(OCCUPANCY, [0, 1]).all() or np.any(OCCUPANCY.sum(axis=1) == 0):
        raise ValueError("Invalid candidate occupancy matrix")
    if ROOM_INDEX.shape != (len(c),) or not np.isfinite(ROOM_INDEX).all() or not np.equal(ROOM_INDEX, np.floor(ROOM_INDEX)).all():
        raise ValueError("Invalid candidate room indices")
    OCCUPANCY = OCCUPANCY.astype(int)
    ROOM_INDEX = ROOM_INDEX.astype(int)
    PRIORITY = np.lexsort((c.index.to_numpy(str), pd.to_datetime(c.arrival_date).to_numpy()))
    ROOM_INDEXEVENUE = c.simulated_stay_revenue.to_numpy(float)
    N = len(c)
    NIGHTS = [np.flatnonzero(row) for row in OCCUPANCY]
    raw = data['instances']
    if isinstance(raw,list): raw = {v['instance_id']:v for v in raw}
    ENVIRONMENTS = {k:dict(available_capacity=np.asarray(v['available_capacity_matrix']), committed_occupancy=np.asarray(v['committed_occupancy_matrix']), physical_capacity=np.asarray(v['physical_capacity_matrix']), conservative_chromosome=np.asarray(v['feasible_reference']['chromosome'])) for k,v in raw.items()}
    candidate_probabilities = c.p_show.to_numpy(float)
    if N != cfg['candidate_count'] or not c.index.is_unique:
        raise ValueError("Invalid candidate count or identifiers")
    validate_probabilities(candidate_probabilities)
    validate_finance()
    for env in ENVIRONMENTS.values():
        validate_environment(env)
        x = env['conservative_chromosome']
        if x.shape != (N,) or not np.isin(x, [0, 1]).all():
            raise ValueError("Invalid conservative chromosome")
    return c


def robust_metrics(x, name, samples):
    validate_samples(samples)
    results = {k:evaluate(x,name,z) for k,z in samples.items()}
    m = results['independent'].copy()
    m['condition_risks'] = {k:v['relocation_probability'] for k,v in results.items()}
    m['independent_relocation_probability'] = m['relocation_probability']
    m['relocation_probability'] = max(m['condition_risks'].values())
    m['feasible'] = m['relocation_probability'] <= risk_limit()
    return m


def greedy(name, samples, budget=1000):
    x = ENVIRONMENTS[name]['conservative_chromosome'].tolist()
    cache = {}
    def score(y):
        key = tuple(y)
        if key not in cache: cache[key] = fitness(robust_metrics(y,name,samples))
        return cache[key]
    score(x)
    while len(cache)<budget:
        improved = False
        for i in range(N):
            y = x.copy()
            y[i] ^= 1
            if score(y)>score(x):
                x = y
                improved = True
                break
            if len(cache)>=budget: break
        if not improved: break
    return dict(chromosome=x, fitness=list(score(x)), unique_evaluations=len(cache))

def scenario_set(seed, count):
    if not isinstance(count, (int, np.integer)) or count <= 0:
        raise ValueError("Scenario count must be a positive integer")
    rng = np.random.default_rng(seed)
    individual = rng.standard_normal((count,N))
    common = rng.standard_normal((count,1))
    rho = probability(SETTINGS['latent_correlation'], 'latent correlation')
    u = ndtr(individual)
    v = ndtr(np.sqrt(rho)*common + np.sqrt(1-rho)*individual)
    q = validate_probabilities(candidate_probabilities)
    adverse = np.clip(q+probability(SETTINGS['adverse_show_probability_shift'], 'adverse shift'),0,1)
    return {k:(draw < prob).astype(np.uint8) for k,draw,prob in [
        ('independent',u,q),('correlated',v,q),('adverse',u,adverse),('correlated_adverse',v,adverse)]}
def upper(events, count, alpha):
    if not isinstance(count, (int, np.integer)) or not isinstance(events, (int, np.integer)) or count <= 0 or not 0 <= events <= count or not 0 < alpha < .5:
        raise ValueError("Invalid Wilson bound arguments")
    z = norm.ppf(1-alpha)
    p = events/count
    return float((p+z*z/(2*count)+z*np.sqrt(p*(1-p)/count+z*z/(4*count*count)))/(1+z*z/count))


def assessment(name, strategies, samples, alpha):
    validate_samples(samples)
    rows = []
    for label,x in strategies.items():
        for condition,z in samples.items():
            m = evaluate(x,name,z,risk_limit(operational=True))
            rows.append(dict(instance=name,strategy=label,condition=condition,**m,risk_upper=upper(m['relocation_events'],len(z),alpha)))
    return pd.DataFrame(rows)


def choose(frame, strategies):
    if set(frame.strategy) != set(strategies) or any(len(g) != 4 or set(g.condition) != CONDITIONS for _, g in frame.groupby('strategy')):
        raise ValueError("Incomplete approval assessment")
    if not np.isfinite(frame[['risk_upper', 'mean_profit']].to_numpy()).all() or not frame.risk_upper.between(0, 1).all():
        raise ValueError("Invalid approval metrics")
    independent = frame[frame.condition=='independent'].set_index('strategy')
    baseline = independent.loc['Conservative','mean_profit']
    reasons = {}
    for label,g in frame.groupby('strategy'):
        reasons[label] = dict(
            failed_conditions=g.loc[g.risk_upper > risk_limit(operational=True), 'condition'].tolist(),
            risk_bounds=dict(zip(g.condition, g.risk_upper)),
            profit_gain=float(independent.loc[label, 'mean_profit'] - baseline),
            positive_profit=bool(independent.loc[label, 'mean_profit'] > baseline)
        )
    eligible = [k for k,v in reasons.items() if k!='Conservative' and not v['failed_conditions'] and v['profit_gain']>0]
    chosen = max(eligible,key=lambda k:reasons[k]['profit_gain']) if eligible else 'Conservative'
    return dict(strategy=chosen, chromosome=list(strategies[chosen]),
                eligible=eligible, reasons=reasons,
                decision_reason='Highest eligible approval profit' if eligible else 'No eligible profitable alternative; all-show feasible fallback')
def predict(root, ids):
    import joblib, hashlib
    root = Path(root)
    cfg = json.loads((root/'models/calibration/selected_calibration_config.json').read_text())
    model = root/'models/temporal_robustness/planned_departure__random_forest__alpha_1.00.joblib'
    cal = root/Path(cfg['calibrator_path'].replace(chr(92),'/'))
    for path,key in [(model,'base_model_sha256'),(cal,'calibrator_sha256')]:
        if hashlib.sha256(path.read_bytes()).hexdigest()!=cfg[key]: raise ValueError('Model fingerprint mismatch')
    base_model, calibrator = joblib.load(model),joblib.load(cal)
    folder = root/'data/processed/feature_engineering'
    x, meta = pd.read_csv(folder/'X_test.csv'),pd.read_csv(folder/'metadata_test.csv')
    if len(x) != len(meta) or not meta.record_id.is_unique:
        raise ValueError("Invalid prediction feature alignment")
    x.index = meta.record_id
    x = x.loc[list(ids),cfg['features']]
    def positive(est, values):
        return est.predict_proba(values)[:,list(est.classes_).index(1)]
    eps = calibrator['epsilon']
    raw = np.clip(positive(base_model['pipeline'],x),eps,1-eps)
    return 1-np.clip(positive(calibrator['calibrator'],raw.reshape(-1,1)),eps,1-eps)

def run_live(root, pressure, progress=None):
    """Run one environment with original seeds and full experimental budgets."""
    global candidate_probabilities
    root = Path(root).resolve()
    notify = progress or (lambda message: None)
    with _LOCK:
        start = time.perf_counter()
        notify("Verifying checkpoint and protected inputs")
        path = root / 'results/optimization/notebook07/evaluation_checkpoint.json'
        checkpoint = json.loads(path.read_text())
        if (checkpoint['status'] != 'evaluation_and_robustness_complete'
            or fingerprint({k:v for k,v in checkpoint.items() if k != 'handover_sha256'}) != checkpoint['handover_sha256']
            or fingerprint(checkpoint['frozen']) != checkpoint['frozen_hash']
            or fingerprint(checkpoint['policy']) != checkpoint['policy_hash']
            or checkpoint['strategies'] != checkpoint['frozen']['strategies']):
            raise ValueError('Checkpoint integrity failure')
        protected = {root / k.replace(chr(92), '/'): v for k,v in checkpoint['protected_inputs'].items()}
        protected[path] = sha(path)
        if not all(sha(p) == h for p,h in protected.items()):
            raise ValueError('Protected input fingerprint mismatch')
        cfg = dict(checkpoint['configuration'])
        strategies = copy.deepcopy(checkpoint['strategies'])
        ids = checkpoint['candidate_order']
        if pressure not in strategies:
            raise ValueError('Unknown demand environment')
        notify('Loading trained model and replaying calibrated predictions')
        batch = configure(root, cfg)
        export_path = root / 'data/processed/optimizer_reservations.csv'
        export = pd.read_csv(export_path).set_index('record_id')
        protected[export_path] = sha(export_path)
        if batch.index.tolist() != ids or not export.index.is_unique or not np.allclose(candidate_probabilities, export.loc[ids,'p_show'], rtol=0, atol=1e-12):
            raise ValueError('Candidate alignment failure')
        replayed = predict(root, ids)
        if not np.allclose(replayed, candidate_probabilities, rtol=0, atol=1e-10):
            raise ValueError('Prediction replay mismatch')
        candidate_probabilities = validate_probabilities(replayed)
        group = strategies[pressure]
        if evaluate(group['Conservative'], pressure, np.ones((1,N)))['relocation_events'] != 0:
            raise ValueError('Conservative baseline infeasible')
        notify('Generating four optimization scenario sets')
        opt = scenario_set(12101, cfg['optimization_scenarios'])
        trials = []
        for seed in (42,43,44):
            notify(f'Running robust GA: seed {seed}')
            trials.append(run_ga(pressure, seed, samples=opt))
        winner = max(trials, key=lambda r:r['fitness'])
        notify('Running robust greedy comparator')
        heuristic = greedy(pressure,opt)
        if winner['fitness'][0] != 1 or heuristic['fitness'][0] != 1:
            raise RuntimeError('Optimization feasibility failure')
        group['Robust GA'] = winner['chromosome']
        group['Robust greedy'] = heuristic['chromosome']
        # Retain original family-wise adjustment across all planned environments.
        total = sum(len(set(g) | {'Robust GA','Robust greedy'}) for g in strategies.values())
        alpha_screen = .05 / (4*total)
        alpha_audit = .05 / (4*len(strategies))
        frozen = fingerprint(group)
        notify('Independent policy approval')
        approval = assessment(pressure,group,scenario_set(12102,5000),alpha_screen)
        policy = choose(approval,group)
        policy_hash = fingerprint(policy)
        notify('Separate final safety audit')
        audit = assessment(pressure,group,scenario_set(12103,5000),alpha_audit)
        selected = audit.loc[audit.strategy == policy['strategy']].copy()
        passed = bool(len(selected)==4 and set(selected.condition)==CONDITIONS and selected.risk_upper.le(cfg['operational_risk_limit']).all())
        if fingerprint(group)!=frozen or fingerprint(policy)!=policy_hash or not all(sha(p)==h for p,h in protected.items()):
            raise RuntimeError('Frozen policy or protected input changed')
        baseline = audit.loc[(audit.strategy=='Conservative') & (audit.condition=='independent'),'mean_profit'].iloc[0]
        profit = selected.loc[selected.condition=='independent','mean_profit'].iloc[0]
        decisions = pd.DataFrame({'record_id':ids,'accept':policy['chromosome']}) if passed else None
        notify('Completed' if passed else 'Audit failed: recommendations withheld')
        return dict(pressure=pressure, passed=passed, policy=policy['strategy'], decisions=decisions,
                    expected_contribution=float(profit), gain=float(profit-baseline),
                    risk_upper=float(selected.risk_upper.max()), audit=selected,
                    approval=approval, predictions=pd.DataFrame({'record_id':ids,'p_show':replayed,'p_cancel':1-replayed}),
                    runtime_seconds=time.perf_counter()-start)
