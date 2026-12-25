"""Per-card history kept in Redis, for the streaming scorer.

For each transaction, one Lua script runs inside Redis and does three things
atomically (no other worker can interleave for the same card):

1. Duplicate check: if this transaction ID was processed before, return the
   facts recorded the first time instead of updating anything. Re-processing
   a redelivered message then gives exactly the same features and score.
2. Read the card's history *before* this transaction: count, total amount,
   the latest earlier transaction, and the transactions and amount in the hour
   and day up to this transaction's time.
3. Record this transaction.

Windows are computed by transaction time, not arrival order, so a transaction
that arrives a few minutes late still sees the right hour and day. History
older than one day plus the allowed lateness is pruned.

The facts come back as a HistoryStats, and pipeline.features.history_features
turns them into features, the same function training uses.
"""

from __future__ import annotations

from dataclasses import dataclass

from pipeline.features import DAY, HOUR, HistoryStats, Transaction

ALLOWED_LATENESS = 10 * 60  # seconds; later than this behind the card's newest transaction = "too late"
DEDUPE_TTL = 7 * DAY  # how long a transaction ID is remembered for duplicate checks

# KEYS: 1 card's transactions (sorted set, score = time, member = "id|amount")
#       2 card's totals (hash: count, amt_total, max_ts)
#       3 card's categories (set)
#       4 this transaction's record (string; its existence means "already processed")
# ARGV: 1 transaction id, 2 time, 3 amount, 4 category, 5 dedupe TTL,
#       6 hour, 7 day, 8 retention (day + allowed lateness)
# Returns {is_duplicate, packed facts}. Numbers travel as strings: Redis would
# truncate a Lua number to an integer, and Lua's default number-to-string
# conversion keeps only 14 digits, so floats are formatted with %.17g.
PROCESS_LUA = r"""
local record = redis.call('GET', KEYS[4])
if record then
  return {1, record}
end

local ts = tonumber(ARGV[2])
local hour = tonumber(ARGV[6])
local day = tonumber(ARGV[7])
local retention = tonumber(ARGV[8])

local count = tonumber(redis.call('HGET', KEYS[2], 'count') or '0')
local amt_total = tonumber(redis.call('HGET', KEYS[2], 'amt_total') or '0')
local max_ts_raw = redis.call('HGET', KEYS[2], 'max_ts')
local max_ts = nil
if max_ts_raw then max_ts = tonumber(max_ts_raw) end

-- Latest earlier transaction at or before this one's time.
local prev_ts = ''
local prev = redis.call('ZREVRANGEBYSCORE', KEYS[1], ts, '-inf', 'WITHSCORES', 'LIMIT', 0, 1)
if #prev > 0 then
  prev_ts = prev[2]
elseif max_ts and max_ts <= ts then
  prev_ts = string.format('%.17g', max_ts)
end

local txns_1h = redis.call('ZCOUNT', KEYS[1], ts - hour, ts)
local in_day = redis.call('ZRANGEBYSCORE', KEYS[1], ts - day, ts)
local amt_24h = 0
for _, member in ipairs(in_day) do
  amt_24h = amt_24h + tonumber(string.match(member, '|(.*)$'))
end
local category_seen = redis.call('SISMEMBER', KEYS[3], ARGV[4])

local lateness = 0
if max_ts and max_ts > ts then lateness = max_ts - ts end

local packed = table.concat({
  tostring(count),
  string.format('%.17g', amt_total),
  prev_ts,
  tostring(txns_1h),
  tostring(#in_day),
  string.format('%.17g', amt_24h),
  tostring(category_seen),
  string.format('%.17g', lateness),
}, ',')

-- Record this transaction.
redis.call('ZADD', KEYS[1], ts, ARGV[1] .. '|' .. ARGV[3])
redis.call('HSET', KEYS[2], 'count', count + 1)
redis.call('HSET', KEYS[2], 'amt_total', string.format('%.17g', amt_total + tonumber(ARGV[3])))
local new_max = ts
if max_ts and max_ts > ts then new_max = max_ts end
redis.call('HSET', KEYS[2], 'max_ts', string.format('%.17g', new_max))
redis.call('SADD', KEYS[3], ARGV[4])
redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', '(' .. string.format('%.17g', new_max - retention))
redis.call('SET', KEYS[4], packed, 'EX', tonumber(ARGV[5]))
return {0, packed}
"""


@dataclass(frozen=True)
class Recorded:
    stats: HistoryStats
    duplicate: bool  # this transaction ID was already processed
    lateness_s: float  # how far behind the card's newest earlier-arrived transaction it is

    @property
    def too_late(self) -> bool:
        return self.lateness_s > ALLOWED_LATENESS


def unpack(packed: str) -> tuple[HistoryStats, float]:
    count, amt_total, prev_ts, t1h, t24h, amt_24h, seen, lateness = packed.split(",")
    stats = HistoryStats(
        count=int(count),
        amt_total=float(amt_total),
        prev_ts=float(prev_ts) if prev_ts else None,
        txns_1h=int(t1h),
        txns_24h=int(t24h),
        amt_24h=float(amt_24h),
        category_seen=seen == "1",
    )
    return stats, float(lateness)


class RedisCardStore:
    """Card history in Redis. `client` is a redis.Redis (or fakeredis in tests)."""

    def __init__(self, client, prefix: str = "fraud:", allowed_lateness: float = ALLOWED_LATENESS,
                 dedupe_ttl: int = DEDUPE_TTL):
        self.client = client
        self.prefix = prefix
        self.retention = DAY + allowed_lateness
        self.dedupe_ttl = int(dedupe_ttl)
        self._process = client.register_script(PROCESS_LUA)

    def _keys(self, t: Transaction) -> list[str]:
        card = f"{self.prefix}card:{t.card}"
        return [f"{card}:txns", f"{card}:meta", f"{card}:cats", f"{self.prefix}txn:{t.trans_num}"]

    def _args(self, t: Transaction) -> list:
        return [t.trans_num, repr(float(t.ts)), repr(float(t.amt)), t.category,
                self.dedupe_ttl, HOUR, DAY, self.retention]

    @staticmethod
    def _recorded(reply) -> Recorded:
        duplicate, packed = reply
        if isinstance(packed, bytes):
            packed = packed.decode()
        stats, lateness = unpack(packed)
        return Recorded(stats=stats, duplicate=bool(int(duplicate)), lateness_s=lateness)

    def process(self, t: Transaction) -> Recorded:
        """Read the card's history before `t` and record `t`, atomically."""
        return self._recorded(self._process(keys=self._keys(t), args=self._args(t)))

    def process_many(self, transactions: list[Transaction]) -> list[Recorded]:
        """`process` for several transactions in one round trip to Redis.

        The scripts run one after another, in list order, exactly as separate
        `process` calls would, so two transactions on the same card in one batch
        see each other in the right order. Each script is still atomic.
        """
        if not transactions:
            return []
        pipe = self.client.pipeline(transaction=False)
        for t in transactions:
            self._process(keys=self._keys(t), args=self._args(t), client=pipe)
        return [self._recorded(reply) for reply in pipe.execute()]

    def mark_alerted(self, trans_num: str) -> bool:
        """Record that this transaction's alert was published. False if it already was."""
        return bool(self.client.set(f"{self.prefix}alerted:{trans_num}", 1, nx=True, ex=self.dedupe_ttl))

    def was_alerted(self, trans_num: str) -> bool:
        return bool(self.client.exists(f"{self.prefix}alerted:{trans_num}"))
