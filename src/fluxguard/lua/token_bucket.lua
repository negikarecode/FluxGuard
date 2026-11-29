local key = KEYS[1]
local mode = ARGV[1]
local now_ms = tonumber(ARGV[2])
local rpm_capacity = tonumber(ARGV[3])
local tpm_capacity = tonumber(ARGV[4])
local delta = tonumber(ARGV[5]) or 0

local rpm_rate = rpm_capacity / 60000.0
local tpm_rate = tpm_capacity / 60000.0

local raw_rpm = redis.call("HGET", key, "rpm_tokens")
local raw_tpm = redis.call("HGET", key, "tpm_tokens")
local raw_ts = redis.call("HGET", key, "last_refill_ms")

local rpm_tokens = rpm_capacity
local tpm_tokens = tpm_capacity
local last_refill_ms = now_ms

if raw_rpm and raw_tpm and raw_ts then
    rpm_tokens = tonumber(raw_rpm) or rpm_capacity
    tpm_tokens = tonumber(raw_tpm) or tpm_capacity
    last_refill_ms = tonumber(raw_ts) or now_ms
    local elapsed_ms = math.max(0, now_ms - last_refill_ms)
    rpm_tokens = math.min(rpm_capacity, rpm_tokens + (elapsed_ms * rpm_rate))
    tpm_tokens = math.min(tpm_capacity, tpm_tokens + (elapsed_ms * tpm_rate))
    if now_ms > last_refill_ms then
        last_refill_ms = now_ms
    end
end

if mode == "refund" then
    tpm_tokens = math.max(0, math.min(tpm_capacity, tpm_tokens + delta))
    redis.call(
        "HSET",
        key,
        "rpm_tokens",
        tostring(rpm_tokens),
        "tpm_tokens",
        tostring(tpm_tokens),
        "last_refill_ms",
        tostring(last_refill_ms)
    )
    redis.call("EXPIRE", key, 120)
    return {1, math.floor(rpm_tokens), math.floor(tpm_tokens), 0}
end

local req_cost = 1
local tok_cost = math.max(0, delta)

if rpm_tokens >= req_cost and tpm_tokens >= tok_cost then
    rpm_tokens = rpm_tokens - req_cost
    tpm_tokens = tpm_tokens - tok_cost
    redis.call(
        "HSET",
        key,
        "rpm_tokens",
        tostring(rpm_tokens),
        "tpm_tokens",
        tostring(tpm_tokens),
        "last_refill_ms",
        tostring(last_refill_ms)
    )
    redis.call("EXPIRE", key, 120)
    return {1, math.floor(rpm_tokens), math.floor(tpm_tokens), 0}
end

redis.call(
    "HSET",
    key,
    "rpm_tokens",
    tostring(rpm_tokens),
    "tpm_tokens",
    tostring(tpm_tokens),
    "last_refill_ms",
    tostring(last_refill_ms)
)
redis.call("EXPIRE", key, 120)

local rpm_wait_ms = 0
if rpm_tokens < req_cost and rpm_rate > 0 then
    rpm_wait_ms = (req_cost - rpm_tokens) / rpm_rate
end

local tpm_wait_ms = 0
if tpm_tokens < tok_cost and tpm_rate > 0 then
    tpm_wait_ms = (tok_cost - tpm_tokens) / tpm_rate
end

local wait_ms = math.max(rpm_wait_ms, tpm_wait_ms)
local retry_after = math.max(1, math.ceil(wait_ms / 1000.0))

return {0, math.floor(rpm_tokens), math.floor(tpm_tokens), retry_after}
