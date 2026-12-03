from time import perf_counter

import numpy as np
from scipy.optimize import minimize


class VariableProjection:
    def __init__(self, problem, selected, factors, ridge):
        self.problem, self.selected, self.ridge = problem, selected, ridge
        self.features = problem.f[:, selected].tocsr()
        self.history = (problem.a @ self.features).toarray()
        self.target_features = self.features if problem.target_f is problem.f else problem.target_f[:, selected].tocsr()
        self.target_history = self.history if problem.target_a is problem.a else (problem.target_a @ self.target_features).toarray()
        self.feature_gram = (self.target_features.T @ self.target_features).toarray()
        values, self.feature_vectors = np.linalg.eigh(self.feature_gram)
        self.feature_values = np.maximum(values, 0)
        c, left, right = factors
        z, t, v = problem.components(c, left, right)
        q = z*t
        self.scales = (
            np.sqrt(np.maximum((np.square(problem.g).T @ np.square(t))*np.diag(v.T@v)[None, :]/problem.normalizer+ridge, 1e-12)),
            np.sqrt(np.maximum(problem._left_diagonal(self.features, z, v.T@v, ridge), 1e-12)),
            np.sqrt(np.maximum(np.diag(q.T@q)[:, None]*np.diag(self.feature_gram)[None, :]/problem.normalizer+ridge, 1e-12)),
        )
        self.shapes = (c.shape, left[:, selected].shape)
        self.split = c.size
        self.scale = np.concatenate([s.ravel() for s in self.scales[:2]])
        self.state = {}
        self.hessian_products = 0

    def pack(self, c, left, right):
        return np.concatenate([c.ravel(), left[:, self.selected].ravel()])*self.scale

    def unpack(self, parameters):
        raw = parameters/self.scale
        return raw[:self.split].reshape(self.shapes[0]), raw[self.split:].reshape(self.shapes[1])

    def prepare(self, parameters):
        if np.array_equal(self.state.get('parameters'), parameters):
            return self.state
        p, ridge = self.problem, self.ridge
        c, left = self.unpack(parameters)
        z, t = p.g @ c, self.history @ left.T
        q = z*t
        gram_q = q.T @ q
        values, vectors = np.linalg.eigh(gram_q)
        denominator = self.feature_values[:, None]*np.maximum(values, 0)[None, :]/p.normalizer+ridge

        def solve_right(rhs):
            return self.feature_vectors @ ((self.feature_vectors.T @ rhs @ vectors)/denominator) @ vectors.T

        right = solve_right(self.target_history.T @ q/p.normalizer).T
        gram_v = right @ self.feature_gram @ right.T
        av = self.target_history @ right.T
        cross, predicted = np.sum(q*av), np.sum(gram_q*gram_v)
        centered = (-cross+.5*predicted)/p.normalizer+.5*ridge*sum(np.square(x).sum() for x in (c, left, right))
        sse = p.baseline_sse-2*cross+predicted
        dq = (q @ gram_v-av)/p.normalizer
        gradients = (
            p.g.T @ (dq*t)+ridge*c,
            (self.history.T @ (dq*z)).T+ridge*left,
            (gram_q @ right @ self.feature_gram-q.T @ self.target_history)/p.normalizer+ridge*right,
        )
        scaled = [g/s for g, s in zip(gradients, self.scales)]
        self.state = dict(parameters=parameters.copy(), c=c, left=left, right=right,
                          z=z, t=t, q=q, dq=dq, gram_v=gram_v, solve_right=solve_right,
                          centered_objective=float(centered), objective=float(centered+.5*p.baseline_sse/p.normalizer),
                          sse=float(sse), gradient=np.concatenate([g.ravel() for g in scaled[:2]]),
                          gradient_inf=float(max(np.max(np.abs(g)) for g in gradients)),
                          scaled_gradient_inf=float(max(np.max(np.abs(g)) for g in scaled)),
                          eliminated_gradient_inf=float(np.max(np.abs(scaled[2]))))
        return self.state

    def objective(self, parameters):
        state = self.prepare(parameters)
        return state['centered_objective'], state['gradient']

    def hessp(self, parameters, direction):
        self.hessian_products += 1
        state = self.prepare(parameters)
        dc, dl = self.unpack(direction)
        z, t, q, right = [state[k] for k in ('z', 't', 'q', 'right')]
        dz, dt = self.problem.g @ dc, self.history @ dl.T
        d_q = dz*t+z*dt
        d_gram_q = d_q.T @ q+q.T @ d_q
        dr = state['solve_right']((self.target_history.T @ d_q-self.feature_gram @ right.T @ d_gram_q)/self.problem.normalizer).T
        d_gram_v = dr @ self.feature_gram @ right.T+right @ self.feature_gram @ dr.T
        ddq = (d_q @ state['gram_v']+q @ d_gram_v-self.target_history @ dr.T)/self.problem.normalizer
        hc = self.problem.g.T @ (ddq*t+state['dq']*dt)+self.ridge*dc
        hl = (self.history.T @ (ddq*z+state['dq']*dz)).T+self.ridge*dl
        return np.concatenate([hc.ravel(), hl.ravel()])/self.scale

    def inverse_hessian(self, parameters):
        matrix = np.empty((len(parameters), len(parameters)))
        direction = np.zeros_like(parameters)
        for i in range(len(parameters)):
            direction[i] = 1
            matrix[:, i] = self.hessp(parameters, direction)
            direction[i] = 0
        matrix = (matrix+matrix.T)*.5
        values, vectors = np.linalg.eigh(matrix)
        floor = max(1e-8*float(np.abs(values).max()), 1e-8)
        inverse = (vectors/np.maximum(np.abs(values), floor)) @ vectors.T
        return (inverse+inverse.T) / 2

    def factors(self, parameters):
        state = self.prepare(parameters)
        left = np.zeros((self.shapes[1][0], self.problem.n_features))
        right = np.zeros_like(left)
        left[:, self.selected], right[:, self.selected] = state['left'], state['right']
        return state['c'], left, right

    def solve(self, factors, max_iter, tol, record):
        parameters = self.pack(*factors)
        record(self.prepare(parameters), 'initial')
        iterations, evaluations, message = 0, 0, 'initial_gradient_tolerance'
        for attempt in range(3):
            if self.prepare(parameters)['scaled_gradient_inf'] <= tol or iterations >= max_iter:
                break
            inverse = self.inverse_hessian(parameters)

            def callback(point):
                record(self.prepare(point), 'bfgs')

            result = minimize(self.objective, parameters, jac=True, method='BFGS', callback=callback,
                              options={'maxiter': max_iter-iterations, 'gtol': tol, 'hess_inv0': inverse})
            parameters = result.x
            iterations += int(result.nit)
            evaluations += int(result.nfev)
            message = str(result.message)
        state = self.prepare(parameters)
        converged = state['scaled_gradient_inf'] <= tol
        return self.factors(parameters), dict(
            converged=bool(converged), stop_reason='gradient_tolerance' if converged else ('max_iter' if iterations >= max_iter else 'optimizer_stalled'),
            optimizer_message=message, bfgs_iterations=iterations, evaluations=evaluations,
            hessian_products=self.hessian_products, gradient_inf=state['gradient_inf'],
            scaled_gradient_inf=state['scaled_gradient_inf'], eliminated_gradient_inf=state['eliminated_gradient_inf'],
        )


def support_proposals(problem, factors, selected, ridge, swap_fraction, limit):
    if hasattr(problem, 'propose_supports'):
        return problem.propose_supports(factors, selected, ridge, swap_fraction, limit)
    c, left, right = factors
    outside = np.setdiff1d(np.arange(problem.n_features), selected)
    if not len(outside) or not len(selected):
        return []
    _, _, (_, dl, dr) = problem.loss(*factors, ridge, gradient=True)
    scores = np.square(dl).sum(axis=0)+np.square(dr).sum(axis=0)
    entrants = outside[np.argsort(-scores[outside], kind='stable')]
    importance = np.square(left).sum(axis=0)+np.square(right).sum(axis=0)
    leavers = selected[np.argsort(importance[selected], kind='stable')]
    count = min(max(1, int(np.ceil(len(selected)*swap_fraction))), len(outside), len(selected))
    exchanges = [(entrants[:count], leavers[:count])]
    for distance in range(limit):
        for offset in range(distance+1):
            entering, leaving = distance-offset, offset
            if entering < len(entrants) and leaving < len(leavers):
                exchanges.append((entrants[entering:entering+1], leavers[leaving:leaving+1]))
    proposals, seen = [], set()
    for entering, leaving in exchanges:
        support = np.sort(np.concatenate([np.setdiff1d(selected, leaving), entering]))
        key = tuple(support)
        if key in seen:
            continue
        seen.add(key)
        l_new, r_new = np.zeros_like(left), np.zeros_like(right)
        l_new[:, support], r_new[:, support] = left[:, support], right[:, support]
        for factor, gradient, previous in ((l_new, dl, left), (r_new, dr, right)):
            direction = -gradient[:, entering]
            norms = np.linalg.norm(direction, axis=0)
            fallback = np.ones_like(direction)/np.sqrt(direction.shape[0])
            direction = np.divide(direction, norms[None, :], out=fallback, where=norms[None, :] > 0)
            amplitude = max(float(np.median(np.linalg.norm(previous[:, selected], axis=0))), 1e-6)
            factor[:, entering] = amplitude*direction
        proposals.append(dict(selected=support, initial=(c.copy(), l_new, r_new), swaps=len(entering)))
        if len(proposals) >= limit:
            break
    return proposals


def screen_supports(problem, factors, selected, ridge, swap_fraction, limit, warmup_iter, cg_max_iter, cg_tol):
    proposals = support_proposals(problem, factors, selected, ridge, swap_fraction, limit)
    truncated = 0
    for proposal in proposals:
        proposed = proposal['initial']
        for _ in range(warmup_iter):
            *proposed, _, _, info = problem._sweep(*proposed, proposal['selected'], ridge, cg_max_iter, cg_tol)
            truncated += info
        proposal['factors'] = proposed
        proposal['value'] = problem.loss(*proposed, ridge)[0]
    return sorted(proposals, key=lambda row: row['value']), truncated


def fit_varpro(problem, rank, size, ridge, max_iter, tol, seed, n_starts, initialization,
               swap_fraction, cg_max_iter, cg_tol, warmup_iter, support_max_iter,
               support_candidates=6, support_refits=2, support_warmup_iter=3):
    if ridge <= 0:
        raise ValueError('varpro_bfgs requires positive ridge regularization')
    histories, candidates = [], []
    cg_truncations, total_swaps = 0, 0
    total_iterations = total_evaluations = total_hessian_products = smooth_fits = 0
    screened_supports = refitted_supports = failed_support_refits = support_warmup_iterations = 0
    started = perf_counter()
    solver_class = getattr(problem, 'projection_solver', VariableProjection)
    for restart in range(n_starts):
        rng = np.random.default_rng(np.random.SeedSequence([seed, restart]))
        selected = problem._initial_support(size, initialization, restart, rng)
        initial_support = selected.copy()
        factors = problem._initialize(rank, selected, rng, cg_max_iter, cg_tol)
        initial_sse = problem.loss(*factors, ridge)[1]
        history = []
        fit_id = 0

        def record(state, phase):
            history.append({**problem._row(len(history), state['objective'], state['sse'], None, None, 0),
                            'restart': restart, 'fit_id': fit_id, 'phase': phase, 'accepted_swaps': 0,
                            'support_accepted': fit_id == 0,
                            'gradient_inf': state['gradient_inf'], 'scaled_gradient_inf': state['scaled_gradient_inf'],
                            'seconds': perf_counter()-started})

        solver = solver_class(problem, selected, factors, ridge)
        for _ in range(warmup_iter):
            *factors, _, _, truncated = problem._sweep(*factors, selected, ridge, cg_max_iter, cg_tol)
            cg_truncations += truncated
        factors, statistics = solver.solve(factors, max_iter, tol, record)
        total_iterations += statistics['bfgs_iterations']
        total_evaluations += statistics['evaluations']
        total_hessian_products += statistics['hessian_products']
        smooth_fits += 1
        support_reason = 'fixed_support' if size == problem.n_features else 'support_search_disabled'
        swaps, support_rounds = 0, 0
        for support_round in range(support_max_iter if size < problem.n_features else 0):
            if not statistics['converged']:
                support_reason = 'coefficient_fit_failed'
                break
            proposals, truncated = screen_supports(problem, factors, selected, ridge, swap_fraction,
                                                   support_candidates, support_warmup_iter, cg_max_iter, cg_tol)
            cg_truncations += truncated
            screened_supports += len(proposals)
            support_warmup_iterations += len(proposals)*support_warmup_iter
            support_rounds += 1
            value = problem.loss(*factors, ridge)[0]
            winner, failures = None, 0
            for proposal in proposals[:support_refits]:
                fit_id += 1
                first_row = len(history)
                new_solver = solver_class(problem, proposal['selected'], proposal['initial'], ridge)
                proposed, new_statistics = new_solver.solve(proposal['factors'], max_iter, tol, record)
                total_iterations += new_statistics['bfgs_iterations']
                total_evaluations += new_statistics['evaluations']
                total_hessian_products += new_statistics['hessian_products']
                smooth_fits += 1
                refitted_supports += 1
                if not new_statistics['converged']:
                    failures += 1
                    failed_support_refits += 1
                    continue
                candidate_value = problem.loss(*proposed, ridge)[0]
                if candidate_value < value-1e-12*max(abs(value), 1.):
                    value = candidate_value
                    winner = dict(factors=proposed, selected=proposal['selected'], statistics=new_statistics,
                                  swaps=proposal['swaps'], history_rows=(first_row, len(history)))
            print(f'canonical restart={restart} support_round={support_round+1} screened={len(proposals)} '
                  f'refitted={min(len(proposals), support_refits)} accepted_swaps={winner["swaps"] if winner else 0} '
                  f'failed_refits={failures} seconds={perf_counter()-started:.1f}', flush=True)
            if winner is None:
                support_reason = 'proposal_fit_failed' if failures else 'no_improving_proposal'
                break
            factors, selected, statistics = winner['factors'], winner['selected'], winner['statistics']
            swaps += winner['swaps']
            first_row, last_row = winner['history_rows']
            for row in history[first_row:last_row]:
                row['support_accepted'] = True
            history[last_row-1]['accepted_swaps'] = winner['swaps']
            support_reason = 'support_max_iter'
        value, sse = problem.loss(*factors, ridge)
        total_swaps += swaps
        histories.extend(history)
        candidates.append(dict(factors=factors, selected=selected, value=value, sse=sse, restart=restart,
                               initial_sse=initial_sse, support_changes=len(np.setdiff1d(selected, initial_support)),
                               support_stop_reason=support_reason, support_rounds=support_rounds, **statistics))
        print(f'canonical restart={restart} objective={value:.9f} grad={statistics["scaled_gradient_inf"]:.3g} '
              f'converged={statistics["converged"]} support={support_reason} seconds={perf_counter()-started:.1f}', flush=True)
    eligible = [row for row in candidates if row['converged']] or candidates
    best = min(eligible, key=lambda row: row['value'])
    problem.c_, problem.left_, problem.right_ = best['factors']
    z, t, _ = problem.components(*best['factors'])
    problem.user_factors_, problem.selected_ = z*t, best['selected']
    problem.diagnostics_ = {
        'algorithm': 'canonical_variable_projection_bfgs', 'optimizer': 'varpro_bfgs',
        'initialization': initialization, 'n_starts': n_starts, 'best_restart': best['restart'],
        'converged': best['converged'], 'stop_reason': best['stop_reason'],
        'gradient_inf': best['gradient_inf'], 'scaled_gradient_inf': best['scaled_gradient_inf'],
        'eliminated_gradient_inf': best['eliminated_gradient_inf'], 'gradient_tolerance': tol,
        'optimizer_message': best['optimizer_message'], 'n_iter': best['bfgs_iterations'],
        'n_converged_starts': sum(row['converged'] for row in candidates),
        'all_starts_converged': all(row['converged'] for row in candidates),
        'total_iterations': total_iterations, 'total_swaps': total_swaps,
        'total_evaluations': total_evaluations, 'total_hessian_products': total_hessian_products,
        'smooth_fits': smooth_fits, 'warmup_iterations': n_starts*warmup_iter,
        'screened_supports': screened_supports, 'refitted_supports': refitted_supports,
        'failed_support_refits': failed_support_refits, 'support_warmup_iterations': support_warmup_iterations,
        'support_changes': best['support_changes'], 'support_rounds': best['support_rounds'],
        'support_stop_reason': best['support_stop_reason'],
        'support_search_complete': best['support_stop_reason'] in {'fixed_support', 'no_improving_proposal'},
        'cg_truncations': cg_truncations, 'requested_rank': rank,
        'effective_history_dim': problem.g.shape[1], 'n_selected': size,
        'n_active_groups': int(np.count_nonzero(np.square(problem.left_).sum(axis=0)+np.square(problem.right_).sum(axis=0))),
        'n_users': problem.n_users, 'n_train_items': problem.n_items, 'n_features': problem.n_features,
        'baseline_sse': problem.baseline_sse, 'initial_sse': best['initial_sse'],
        'train_sse': best['sse'], 'relative_train_sse': best['sse']/problem.baseline_sse,
        'train_objective': best['value'], 'ridge': ridge, 'history': histories,
    }
    return problem
