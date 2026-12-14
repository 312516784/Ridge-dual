"""Step the frozen Original-S D0 replay one tile and one issue day at a time."""

from collections import deque
from datetime import date
from hashlib import sha256
from time import perf_counter_ns

import numpy as np

from types import SimpleNamespace
from datetime import timedelta
DAY,HISTORY,HORIZON=timedelta(days=1),45,30
cube=SimpleNamespace(FIRST_ISSUE=date(2023,12,31),LAST_ISSUE=date(2024,12,1),CHANNELS=tuple(range(6)))
def require(ok,msg):
    if not ok:raise ValueError(msg)



class SelectedLiveClock:
    """Run native release and issue callbacks with the original trace contract.

    The caller drives every calendar day from the first issue through final
    maturity. Call release before issue on an issuance day. Native adapter
    state retains the information needed for feedback. This clock keeps issue
    ordinals and trace metadata plus the fixed support.

    Time release and issue outside this class, with the desired device
    synchronization. The last_*_witness_ns properties report only SHA witness
    work measured inside the corresponding method.
    """

    def __init__(self, provider, adapter, issues):
        self.issues = tuple(issues)
        require(self.issues and all(type(day) is date for day in self.issues)
                and all(right == left + DAY for left, right in zip(self.issues, self.issues[1:]))
                and self.issues[0] >= cube.FIRST_ISSUE and self.issues[-1] <= cube.LAST_ISSUE,
                "Unexpected registered issue calendar")
        self._provider, self._adapter = provider, adapter
        self._begin, self._end = getattr(adapter, "begin_day", None), getattr(adapter, "end_day", None)
        self._first, self._last_issue = self.issues[0], self.issues[-1]
        self.final = self._last_issue + HORIZON * DAY
        self._next_release = self._first
        self._issue_due = None
        self._interrupted = False
        self._issued = 0
        self._matured = []
        self._pending = deque()

        support = np.array(provider.evaluation_support, dtype=bool, order="C", copy=True)
        require(support.ndim == 2 and support.any(), "Expected a nonempty fixed evaluation support")
        support.flags.writeable = False
        self._support = support
        self._label_mask = np.broadcast_to(support, (len(cube.CHANNELS), *support.shape))
        self._history_mask = np.broadcast_to(self._label_mask, (HISTORY, *self._label_mask.shape))
        self._forecast_shape = (HORIZON, *self._label_mask.shape)
        self._fixed_cells = int(self._label_mask.sum())
        self._input_hash, self._label_hash, self._address_hash = sha256(), sha256(), sha256()
        self._lead_counts = [0] * HORIZON
        self._released = []
        self.last_release_witness_ns = self.last_issue_witness_ns = 0

    @property
    def issued(self):
        return self._issued

    @property
    def matured(self):
        return len(self._matured)

    @property
    def pending(self):
        return tuple(self._pending)

    def release(self, day):
        require(not self._interrupted, "Cannot resume an interrupted native clock step")
        require(day == self._next_release and day <= self.final and self._issue_due is None,
                "Release requires the next calendar day and any prior issue must be made")
        self._interrupted = True
        self.last_release_witness_ns = 0
        ordinal = day.toordinal()
        if self._begin is not None:
            self._begin(ordinal)
        arrivals = [(origin, ordinal - origin) for origin in self._pending]
        if arrivals:
            require(all(1 <= lead <= HORIZON for _, lead in arrivals), "Pending issue missed a legal release")
            field = np.array(self._provider.released(day), dtype="<f4", order="C", copy=True)
            require(field.shape == self._label_mask.shape and np.array_equal(np.isfinite(field), self._label_mask)
                    and np.isnan(field[~self._label_mask]).all(),
                    f"Exact released target support differs on {day}")
            start = perf_counter_ns()
            self._label_hash.update(day.isoformat().encode("ascii"))
            self._label_hash.update(memoryview(field).cast("B"))
            self.last_release_witness_ns = perf_counter_ns() - start

            for origin, lead in arrivals:
                self._adapter.observe(origin, lead, ordinal, field)
                self._lead_counts[lead - 1] += 1
                if lead == HORIZON:
                    require(origin == self._pending[0], "Mature issues must leave in issuance order")
                    self._pending.popleft()
                    self._matured.append(date.fromordinal(origin))
            self._released.append({"date": day.isoformat(), "origin_leads": len(arrivals),
                                   "finite_label_elements": len(arrivals) * self._fixed_cells})
        if self._end is not None:
            self._end()
        if arrivals:
            start = perf_counter_ns()
            for origin, lead in arrivals:
                self._address_hash.update(f"{origin}:{lead}:{ordinal}\n".encode("ascii"))
            self.last_release_witness_ns += perf_counter_ns() - start
        self._next_release = day + DAY
        if day <= self._last_issue:
            self._issue_due = day
        self._interrupted = False

    def issue(self, day):
        require(not self._interrupted, "Cannot resume an interrupted native clock step")
        require(self._issue_due is not None and day == self._issue_due,
                "Issue requires today's completed release and a registered issue date")
        self._interrupted = True
        history = np.array(self._provider.inputs(day), dtype="<f4", order="C", copy=True)
        require(history.shape == self._history_mask.shape
                and np.array_equal(np.isfinite(history), self._history_mask),
                f"Exact observations differ at issue {day}")
        start = perf_counter_ns()
        self._input_hash.update(day.isoformat().encode("ascii"))
        self._input_hash.update(memoryview(history).cast("B"))
        self.last_issue_witness_ns = perf_counter_ns() - start

        origin = day.toordinal()
        forecast = np.array(self._adapter.issue(origin, history), dtype="<f4", order="C", copy=True)
        require(forecast.shape == self._forecast_shape
                and np.isfinite(forecast[..., self._support]).all() and not np.isinf(forecast).any(),
                f"Forecast support differs at issue {day}")
        self._pending.append(origin)
        self._issued += 1
        self._issue_due = None
        self._interrupted = False
        return forecast

    def finish(self):
        require(not self._interrupted, "Cannot finish an interrupted native clock step")
        require(self._next_release == self.final + DAY and self._issue_due is None and not self._pending
                and tuple(self._matured) == self.issues and self.issued == len(self.issues)
                and self._lead_counts == [self.issued] * HORIZON, "Historical release or maturity counts differ")
        require(len(self._released) == (self.final - self._first).days
                and self._released[0]["date"] == (self._first + DAY).isoformat()
                and self._released[-1]["date"] == self.final.isoformat(),
                "Cold start must only learn from already issued forecasts")
        return {
            "input_history_sha256": self._input_hash.hexdigest(),
            "released_truth_sha256": self._label_hash.hexdigest(),
            "feedback_addresses_sha256": self._address_hash.hexdigest(),
            "feedback_events_per_lead": self._lead_counts.copy(),
            "feedback_events": sum(self._lead_counts),
            "feedback_scalar_labels": sum(row["finite_label_elements"] for row in self._released),
            "feedback_daily": [row.copy() for row in self._released],
            "issued": self.issued,
            "matured": self.matured,
        }
