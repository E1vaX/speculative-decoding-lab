"""Online conditional acceptance and recovery-aware lookahead. No task label input."""

from statistics import mean


class Controller:
    def __init__(self, tables, size, variant):
        self.variant = variant
        self.table = tables[str(size)].copy()
        self.prior = self.table.pop("p")
        if variant == "average":
            self.table = {k: mean(t[k] for t in tables.values()) for k in self.table}
        self.hit = [0.0] * 8
        self.seen = [0.0] * 8

    def update(self, proposed, accepted):
        if not 0 <= accepted <= proposed <= 8:
            raise ValueError("Invalid acceptance count")
        for i in range(8):
            decay = 0.85 if proposed else 0.60
            self.hit[i] *= decay
            self.seen[i] *= decay
            if i < proposed and i <= accepted:
                self.hit[i] += int(i < accepted)
                self.seen[i] += 1

    def advance(self, k):
        p = result = 1.0
        for i in range(k):
            p *= (self.prior[i] * 3 + self.hit[i]) / (3 + self.seen[i])
            result += p
        return result

    def surcharge(self, gap, cold):
        c = self.table
        if cold:
            return max(0.0, c["Dpre"] - c["D1"])
        if gap <= 2:
            return 0.0
        return max(0.0, c["D5" if gap <= 5 else "D9" if gap <= 9 else "D17"] - c["D1"])

    def round_ms(self, k, gap, cold, initial):
        c = self.table
        if not k:
            return c["Tpre" if initial else "T1"]
        q = min([3, 5, 9], key=lambda v: abs(v - k - 1))
        cost = (c["Tpre"] if initial else c[f"T{q}"]) + k * c["D1"]
        if gap == 2 and not cold:
            cost += c["D2"] - c["D1"]
        return cost + self.surcharge(gap, cold)

    def choose(self, remaining, gap, cold, initial):
        c = self.table
        choices = []
        for k in (2, 4, 8):
            if k >= remaining:
                continue
            base = self.round_ms(k, gap, False, False)
            base -= self.surcharge(gap, False)
            extra = 0 if self.variant == "no_switch" else self.surcharge(gap, cold)
            cost = base / self.advance(k) + extra / remaining
            choices.append((cost, k))
        if not choices:
            return 0
        cost, k = min(choices)
        if self.variant == "probe" and initial:
            return 2
        if self.variant != "forced" and cost >= 0.95 * c["T1"]:
            return 0
        return k
