"""Budgeted native observations and benchmark target metrics.

These functions never run a planner. Times must already include the native
planner factory and query setup. All algorithms must use the same logger;
an exact FLIT callback cannot be compared against a polled FIT/EIT timestamp.
The existing PDT plot may interpolate; these decision metrics never do.
"""
import math
import statistics


def pdt_median(values):
    """PDT INDEX_ROUNDING::UP: sorted[ceil(.5 * (N - 1))].

    Keep failures as +infinity. For even N this is the upper middle value,
    not the mean of the middle pair or the inverse-CDF 50% hitting time.
    """
    values = sorted(values)
    if not values or any(math.isnan(v) or v == -math.inf for v in values):
        raise ValueError('Empty or invalid population')
    return values[len(values) // 2]


def budgeted_run(records, budget):
    """Prepare one run for metrics and the existing PDT report writer.

    records: ordered (elapsed seconds, best cost), with None/+inf unsolved.
    Late results are preserved separately, never backfilled into the budget.
    The returned report records include 0 and H and contain no later points.
    None is the JSON representation of infinite cost. A native writer must
    convert it to +infinity, never zero. Retain the original raw log as well.
    """
    if not math.isfinite(budget) or budget <= 0:
        raise ValueError('Invalid budget')
    previous_time, previous_cost = -1.0, math.inf
    events, report, overshoot = [], [(0.0, None)], []
    for time, cost in records:
        value = math.inf if cost is None else float(cost)
        if not math.isfinite(time) or time < 0 or time < previous_time:
            raise ValueError('Non-finite, negative or unordered observation time')
        if math.isnan(value) or value <= 0 or value > previous_cost:
            raise ValueError('Invalid or worsening incumbent cost')
        if time == 0 and math.isfinite(value):
            raise ValueError('A finite solution needs a positive measured time')
        encoded = None if value == math.inf else value
        if time > budget:
            overshoot.append((time, encoded))
        else:
            if value < previous_cost:
                if events and events[-1][0] == time:
                    events[-1] = (time, value)
                else:
                    events.append((time, value))
            # PDT's interpolator requires a unique ordinate for each time.
            # Same-time observations use the last (best) incumbent.
            if report[-1][0] == time:
                report[-1] = (time, encoded)
            else:
                report.append((time, encoded))
        previous_time, previous_cost = time, value
    final_cost = events[-1][1] if events else None
    if report[-1][0] < budget:
        report.append((budget, final_cost))
    return {
        'first_solution_seconds': events[0][0] if events else None,
        'initial_cost': events[0][1] if events else None,
        'final_cost': final_cost,
        'events': events,
        'report_records': report,
        'beyond_budget_records': overshoot,
    }


def quantile_speed_review(flit_times, baseline_times, cfg):
    """All runs, including failures; no interpolation or missing-point removal."""
    target = cfg['benchmark_target']
    budget = cfg['scene']['maxTime']

    def hitting_times(times):
        if not times:
            raise ValueError('Empty evaluation set')
        values = []
        for value in times:
            if value is None or value == math.inf:
                values.append(math.inf)
            elif not math.isfinite(value) or value <= 0:
                raise ValueError('Invalid first-solution time')
            else:
                values.append(value if value <= budget else math.inf)
        values.sort()
        return [values[(p * len(values) + 99) // 100 - 1]
                for p in target['success_percentiles']]

    lt, bt = hitting_times(flit_times), hitting_times(baseline_times)
    gains = [1 - l / b if math.isfinite(l) and math.isfinite(b) else None
             for l, b in zip(lt, bt)]
    complete = all(g is not None for g in gains)
    mean = statistics.mean(gains) if complete else None
    tolerance = target['ratio_roundoff_tolerance']
    wins = sum(g is not None and g > tolerance for g in gains)
    return {
        'time_reductions': gains,
        'missing_reasons': [None if math.isfinite(l) and math.isfinite(b) else
                            'both_unreached' if not math.isfinite(l) and not math.isfinite(b) else
                            'FLIT_unreached' if not math.isfinite(l) else 'baseline_unreached'
                            for l, b in zip(lt, bt)],
        'mean_time_reduction': mean,
        'faster_positions': wins,
        'status': ('not_fully_evaluable' if not complete else
                   'point_estimate_target_met' if
                   mean + tolerance >= target['minimum_mean_time_reduction_each'] and
                   wins >= target['minimum_faster_positions_each'] else
                   'point_estimate_target_not_met'),
    }
