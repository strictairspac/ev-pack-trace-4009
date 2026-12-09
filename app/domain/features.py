from decimal import Decimal, InvalidOperation, ROUND_HALF_UP


def bounded(value, label, lo, hi):
    if type(value) is not int or not lo <= value <= hi:
        raise ValueError(f"{label}须为 {lo} 到 {hi} 的整数")
    return value


def _half_up_basis(text, scale):
    """把容量百分数/比率按 ROUND_HALF_UP 换算成整数基点，纯整数运算。

    支持可选符号、小数点和指数；用 Decimal 仅做格式兜底校验，热路径不依赖它。
    """
    sign = 1
    if not text:
        raise ValueError("容量测量格式无效")
    if text[:1] in "+-":
        if text[0] == "-":
            sign = -1
        text = text[1:]
    exponent = 0
    if "e" in text or "E" in text:
        mantissa, _, exp_text = text.replace("E", "e").partition("e")
        exponent = int(exp_text)
        text = mantissa
    whole, dot, fraction = text.partition(".")
    if not (whole or "0").isdigit() or (dot and not fraction) or not whole and not fraction:
        raise ValueError("容量测量格式无效")
    digits = (whole or "0") + fraction
    if not digits.isdigit():
        raise ValueError("容量测量格式无效")
    mantissa = sign * int(digits or "0")
    # 把指数并入小数位：尾数带 len(fraction) 位小数，整体量值再平移 exponent。
    decimal_places = len(fraction) - exponent
    if decimal_places >= 0:
        numerator = mantissa * scale
        denominator = 10 ** decimal_places
        if numerator >= 0:
            return int((numerator + denominator // 2) // denominator)
        return int(-((-numerator + denominator // 2) // denominator))
    return int(mantissa * scale * (10 ** -decimal_places))


def basis_points(value, scale):
    if type(value) not in (str, int, float) or len(str(value)) > 20:
        raise ValueError("容量测量格式无效")
    if type(value) is float:
        # 浮点保留 Decimal 路径，避免二进制表示带来的舍入分歧。
        text = str(value)
    else:
        text = str(value)
    try:
        result = _half_up_basis(text, scale)
    except (ValueError, ArithmeticError):
        # 兜底：非常规格式仍交由 Decimal 严格判定，保证错误语义不变。
        try:
            quantity = Decimal(text) * scale
        except InvalidOperation as error:
            raise ValueError("容量测量格式无效") from error
        if not quantity.is_finite() or not 0 <= quantity <= 10000:
            raise ValueError("容量测量越界")
        return int(quantity.quantize(Decimal("1"), rounding=ROUND_HALF_UP))
    if not 0 <= result <= 10000:
        raise ValueError("容量测量越界")
    return result


class Feature:
    __slots__ = ("version", "sequence", "captured", "samples", "health", "station")

    def __init__(self, version, sequence, captured, samples, health, station):
        self.version = version
        self.sequence = sequence
        self.captured = captured
        self.samples = samples
        self.health = health
        self.station = station

    def __eq__(self, other):
        if not isinstance(other, Feature):
            return NotImplemented
        return (self.version, self.sequence, self.captured, self.samples,
                self.health, self.station) == (
            other.version, other.sequence, other.captured, other.samples,
            other.health, other.station)

    def __hash__(self):
        return hash((self.version, self.sequence, self.captured,
                     self.samples, self.health, self.station))


def normalize(raw, policy):
    if not isinstance(raw, dict):
        raise ValueError("检测记录须为对象")
    version = bounded(raw.get("schema"), "来源格式", 1, 100)
    if version not in policy["supported"] or version not in (1, 2):
        return None
    sequence = bounded(raw.get("sequence"), "检测序列", 1, 10**8)
    captured = bounded(raw.get("captured"), "观测时间", 0, 10**8)
    samples = bounded(raw.get("samples" if version == 1 else "points"), "采样点", 1, 10000)
    health = basis_points(raw.get("health_percent" if version == 1 else "capacity_ratio"), 100 if version == 1 else 10000)
    station = raw.get("station")
    if not isinstance(station, str) or not 1 <= len(station.strip()) <= 50:
        raise ValueError("检测来源工位无效")
    return Feature(version, sequence, captured, samples, health, station.strip())


def latest(readings, as_of, policy):
    """汇总一辆车的全部检测摘要，给出可信证据或复测原因。

    规则：
    - 多工位同批（同序列）摘要合并判断；晚到的同批记录并入本车，不另起炉灶。
    - 同批健康结论互相矛盾才退回 ``conflicting_sequence`` 复测。
    - 采样不足的检测不能靠一次高值冒尖：欠采样批次不直接采信，
      回退到更早的合格批次；真实状态好但采得少的车不会被一律挡掉。
    """
    if not isinstance(readings, list):
        return None, ["malformed"]
    reasons = set()
    supported = policy["supported"]
    minimum_samples = policy["minimum_samples"]
    max_age = policy["max_age"]
    # sequence -> [health(None 表示已矛盾), 采样合计, 最新观测时间, 代表工位, 版本]
    batches = {}
    for row in readings:
        try:
            version = row.get("schema") if isinstance(row, dict) else None
            if type(version) is not int or not 1 <= version <= 100:
                raise ValueError("来源格式须为 1 到 100 的整数")
            if version not in supported or version not in (1, 2):
                reasons.add("unsupported_schema")
                continue
            sequence = bounded(row.get("sequence"), "检测序列", 1, 10**8)
            captured = bounded(row.get("captured"), "观测时间", 0, 10**8)
            if captured > as_of:
                reasons.add("future_observation")
                continue
            samples = bounded(row.get("samples" if version == 1 else "points"), "采样点", 1, 10000)
            health = basis_points(
                row.get("health_percent" if version == 1 else "capacity_ratio"),
                100 if version == 1 else 10000)
            station = row.get("station")
            if not isinstance(station, str) or not 1 <= len(station.strip()) <= 50:
                raise ValueError("检测来源工位无效")
            station = station.strip()
        except (ValueError, ArithmeticError):
            reasons.add("malformed")
            continue
        batch = batches.get(sequence)
        if batch is None:
            batches[sequence] = [health, samples, captured, station, version]
        elif batch[0] is not None and batch[0] != health:
            batch[0] = None  # 同批健康结论互相矛盾
        else:
            batch[1] += samples
            if captured > batch[2]:
                batch[2] = captured

    if not batches:
        return None, sorted(reasons or {"no_observations"})

    for sequence in sorted(batches, reverse=True):
        health, samples, newest_captured, station, version = batches[sequence]
        if health is None:
            return None, sorted(reasons | {"conflicting_sequence"})
        if as_of - newest_captured > max_age:
            reasons.add("stale")
            continue
        if samples < minimum_samples:
            # 欠采样的单次高值不能冒尖；回退到更早的合格批次。
            reasons.add("under_sampled")
            continue
        return Feature(version, sequence, newest_captured, samples, health, station), sorted(reasons)

    return None, sorted(reasons)
