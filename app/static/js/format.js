// Times are always New York time; numbers keep "forecast minus recorded" consistent with what is printed beside them.
const formatter = (options) => new Intl.DateTimeFormat("en-GB", { timeZone: "America/New_York", hourCycle: "h23", ...options });
const TIME = formatter({ hour: "2-digit", minute: "2-digit" });
const DAY = formatter({ weekday: "short", day: "numeric", month: "short" });
const WEEKDAY = formatter({ weekday: "short" });

export const time = (ts) => TIME.format(ts * 1000);
export const day = (ts) => DAY.format(ts * 1000).replace(",", "");
export const weekday = (ts) => WEEKDAY.format(ts * 1000);
export const moment = (ts) => `${day(ts)} ${time(ts)}`;

export function span(from, to) {
  const lastDay = day(to - 1), end = time(to) === "00:00" ? "24:00" : time(to);
  return day(from) === lastDay ? `${day(from)}, ${time(from)}–${end}` : `${day(from)} ${time(from)} – ${lastDay} ${end}`;
}

export function duration(bins) {
  if (bins < 4) return `${bins * 15} min`;
  const hours = bins / 4;
  if (hours >= 48) return `${(hours / 24).toFixed(1).replace(".0", "")} days`;
  return `${Number.isInteger(hours) ? hours : hours.toFixed(1)} h`;
}

export const lead = (minutes) => (minutes < 60 ? `${minutes} min` : minutes === 60 ? "1 hour" : `${minutes / 60} hours`);
export const count = (x, digits = 0) =>
  x.toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits });
export const percent = (x, digits = 0) => `${(100 * x).toFixed(digits)}%`;

export function signed(x, digits = 0) {
  const text = count(Math.abs(x), digits);
  return Number(text.replaceAll(",", "")) === 0 ? text : (x > 0 ? "+" : "−") + text;
}

// One decimal below 100, none above; numbers listed together share the precision of the largest.
export const decimals = (values) => (Math.max(...values) >= 100 ? 0 : 1);

// Expected, recorded and error as printed: the error is taken from the printed expectation, so the three always add up.
export function trio(expected, recorded, digits = decimals([expected, recorded])) {
  const e = Number(expected.toFixed(digits));
  return { expected: count(e, digits), recorded: count(recorded), error: signed(e - recorded, digits), value: e - recorded };
}
