const REFRESH_MS = 10 * 60 * 1000;
const STALE_MS = 3 * 60 * 60 * 1000;
const HOUR_MS = 60 * 60 * 1000;
const MARGIN = { top: 24, right: 28, bottom: 28, left: 32 };
const MESSAGES = {
  no_data: "尚未收集到觀測資料，請稍後再試。",
  rate_limited: "請求過於頻繁，請一分鐘後再試。",
};

const $ = (id) => document.getElementById(id);
const toTime = (local) => Date.parse(`${local}:00+08:00`);
const clock = new Intl.DateTimeFormat("zh-TW", {
  timeZone: "Asia/Taipei", hour: "2-digit", minute: "2-digit", hourCycle: "h23",
});
const dayClock = new Intl.DateTimeFormat("zh-TW", {
  timeZone: "Asia/Taipei", month: "numeric", day: "numeric", hour: "2-digit", minute: "2-digit", hourCycle: "h23",
});

const NAMES = { observed: "觀測", mlp: "MLP", lstm: "LSTM", gru: "GRU" };

let data = null;
let observed = [];
let models = [];
let times = [];
let activeModel = null;
let selected = null;

function html(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function svg(tag, attributes, text) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
  if (text !== undefined) node.textContent = text;
  return node;
}

function latest(observations, field) {
  return observations.findLast((row) => row[field] !== undefined)?.[field];
}

function activeForecast() {
  return models.find((model) => model.name === activeModel);
}

function renderSummary() {
  const forecast = activeForecast();
  const items = [
    ["目前 PM2.5", latest(data.observations, "PM2.5"), "μg/m³", "hero"],
    ...(forecast ? [[`6 小時後（${NAMES[forecast.name]}）`, forecast.points.at(-1).value, "μg/m³", "hero"]] : []),
    ["氣溫", latest(data.observations, "AMB_TEMP"), "°C"],
    ["相對濕度", latest(data.observations, "RH"), "%"],
    ["風速", latest(data.observations, "WIND_SPEED"), "m/s"],
  ];
  $("summary").replaceChildren(...items.map(([label, value, unit, className]) => {
    const group = html("div", undefined, className);
    const number = html("dd", value ?? "—");
    if (value !== undefined) number.append(html("small", unit));
    group.append(html("dt", label), number);
    return group;
  }));
}

function renderModels() {
  $("models").replaceChildren(...models.map(({ name }) => {
    const label = html("label", undefined, name);
    const input = html("input");
    Object.assign(input, { type: "radio", name: "model", value: name, checked: name === activeModel });
    input.addEventListener("change", () => activate(name));
    label.append(input, html("i", undefined, "key"), NAMES[name]);
    return label;
  }));
}

function renderTable() {
  const columns = ["時間", NAMES.observed, ...models.map(({ name }) => NAMES[name])];
  $("columns").replaceChildren(...columns.map((column) => {
    const cell = html("th", column);
    cell.scope = "col";
    return cell;
  }));
  $("rows").replaceChildren(...times.toReversed().map((time) => {
    const row = html("tr");
    row.append(html("td", dayClock.format(time)));
    for (const { points } of [{ points: observed }, ...models]) {
      const point = points.find((candidate) => candidate.time === time);
      row.append(html("td", point ? withError(point) : "—"));
    }
    return row;
  }));
}

function withError({ value, rmse }) {
  return rmse ? `${value} ± ${rmse}` : `${value}`;
}

function linePath(series, x, y) {
  return series.map((point, i) => {
    const gap = i === 0 || point.time - series[i - 1].time > HOUR_MS;
    return `${gap ? "M" : "L"}${x(point.time)},${y(point.value)}`;
  }).join("");
}

function niceStep(max) {
  return [1, 2, 5, 10, 20, 50, 100, 200, 500].find((step) => max / step <= 5);
}

function renderChart() {
  const chart = $("chart");
  const { clientWidth: width, clientHeight: height } = chart;
  if (!width || !times.length) return;

  const active = activeForecast();
  const origin = active && observed.findLast((point) => point.time < active.points[0].time);
  const highest = Math.max(10, ...[observed, ...models.map((model) => model.points)].flat()
    .map((point) => point.value + (point.rmse ?? 0)));
  const step = niceStep(highest);
  const top = Math.ceil(highest / step) * step;
  const start = times[0];
  const span = Math.max(times.at(-1) - start, HOUR_MS);
  const x = (time) => MARGIN.left + ((time - start) / span) * (width - MARGIN.left - MARGIN.right);
  const y = (value) => height - MARGIN.bottom - (value / top) * (height - MARGIN.top - MARGIN.bottom);
  const dot = (name, point) => svg("circle", { class: `dot ${name}`, cx: x(point.time), cy: y(point.value), r: 5 });

  const root = svg("svg", { width, height, "aria-hidden": "true" });
  for (let value = 0; value <= top; value += step) {
    root.append(
      svg("line", { class: "grid", x1: MARGIN.left, x2: width - MARGIN.right, y1: y(value), y2: y(value) }),
      svg("text", { x: MARGIN.left - 8, y: y(value) + 4, "text-anchor": "end" }, value),
    );
  }
  const tickHours = width < 560 ? 6 : 3;
  for (let time = start; time <= start + span; time += HOUR_MS) {
    if ((time / HOUR_MS + 8) % tickHours === 0) {
      root.append(svg("text", { x: x(time), y: height - 6, "text-anchor": "middle" }, clock.format(time)));
    }
  }

  const joined = (points) => (origin ? [origin, ...points] : points);
  if (active) {
    const edge = (sign) => joined(active.points)
      .map((p) => `${x(p.time)},${y(Math.max(p.value + sign * (p.rmse ?? 0), 0))}`);
    root.append(svg("polygon", { class: `band-area ${active.name}`, points: [...edge(1), ...edge(-1).reverse()].join(" ") }));
  }
  const activeLast = models.toSorted((a, b) => (a === active) - (b === active));
  for (const { name, points } of activeLast) {
    root.append(svg("path", { class: `line ${name}`, d: linePath(joined(points), x, y) }));
  }
  root.append(svg("path", { class: "line observed", d: linePath(observed, x, y) }));

  for (const [name, point] of [["observed", observed.at(-1)], [active?.name, active?.points.at(-1)]]) {
    if (!point) continue;
    root.append(
      dot(name, point),
      svg("text", { class: "value", x: x(point.time), y: y(point.value) - 12, "text-anchor": "middle" }, point.value),
    );
  }

  const time = times[selected];
  const readings = [{ name: "observed", points: observed }, ...models]
    .map(({ name, points }) => ({ name, point: points.find((candidate) => candidate.time === time) }))
    .filter(({ point }) => point);
  if (time) {
    root.append(svg("line", { class: "crosshair", x1: x(time), x2: x(time), y1: MARGIN.top, y2: height - MARGIN.bottom }));
    root.append(...readings.map(({ name, point }) => dot(name, point)));
  }
  chart.replaceChildren(root);
  renderTooltip(time, readings, time && x(time) + chart.offsetLeft);
  chart.onpointermove = (event) => {
    const pointer = event.clientX - chart.getBoundingClientRect().left;
    const distances = times.map((candidate) => Math.abs(x(candidate) - pointer));
    select(distances.indexOf(Math.min(...distances)));
  };
}

function renderTooltip(time, readings, left) {
  const tooltip = $("tooltip");
  tooltip.hidden = !time;
  if (!time) return;
  tooltip.replaceChildren(html("p", dayClock.format(time)), ...readings.map(({ name, point }) => {
    const row = html("div", undefined, name);
    row.append(html("i", undefined, "key"), html("strong", withError(point)), NAMES[name]);
    return row;
  }));
  const flip = left > tooltip.parentElement.clientWidth / 2;
  tooltip.style.left = `${flip ? left - tooltip.offsetWidth - 12 : left + 12}px`;
}

function select(index) {
  if (index === selected) return;
  selected = index;
  renderChart();
}

function activate(name) {
  activeModel = name;
  $("band-key").className = name;
  renderSummary();
  renderChart();
}

function showStatus(message) {
  $("status").textContent = message;
  $("status").hidden = !message;
}

function render(body) {
  data = body;
  observed = data.observations
    .filter((row) => row["PM2.5"] !== undefined)
    .map((row) => ({ time: toTime(row.time), value: row["PM2.5"] }));
  models = data.forecasts.map(({ model, rmse, "PM2.5": values }) => ({
    name: model,
    points: values.map((value, i) => ({ time: toTime(data.times[i]), value, rmse: rmse[i] })),
  }));
  times = [...new Set([observed, ...models.map((model) => model.points)].flat().map((point) => point.time))]
    .sort((a, b) => a - b);
  selected = null;

  const updated = toTime(data.observations.at(-1).time);
  $("updated").textContent = `${dayClock.format(updated)} 觀測`;
  $("updated").classList.toggle("stale", Date.now() - updated > STALE_MS);
  showStatus(models.length ? "" : `正在累積觀測資料：${data.ready_hours} / ${data.window} 小時，完成後開始預測。`);
  $("legend").hidden = !models.length;
  $("content").hidden = false;
  $("chart").setAttribute("aria-label", `過去 ${data.window} 小時 PM2.5 觀測與三個模型的未來 6 小時預測，詳細數值見數值表`);

  const best = data.forecasts.toSorted((a, b) => a.avg_rmse - b.avg_rmse)[0]?.model;
  activate(activeForecast()?.name ?? best);
  renderModels();
  renderTable();
}

async function refresh() {
  try {
    const response = await fetch("/api/forecast");
    const body = await response.json();
    if (response.ok) render(body);
    else showStatus(MESSAGES[body.error] ?? "目前無法取得預測，請稍後再試。");
  } catch (error) {
    console.error(error);
    showStatus("無法連線，請檢查網路後重新整理。");
  }
}

$("chart").addEventListener("pointerleave", () => select(null));
$("chart").addEventListener("blur", () => select(null));
$("chart").addEventListener("keydown", (event) => {
  const move = { ArrowLeft: -1, ArrowRight: 1 }[event.key];
  if (!move || !times.length) return;
  event.preventDefault();
  select(Math.min(Math.max((selected ?? times.length - 1) + move, 0), times.length - 1));
});
new ResizeObserver(renderChart).observe($("chart"));
refresh();
setInterval(refresh, REFRESH_MS);
