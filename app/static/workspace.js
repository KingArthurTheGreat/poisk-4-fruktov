"use strict";

const byId = (id) => document.getElementById(id);
const classes = {
  apple: {
    name: "Яблоки",
    singular: "Яблоко",
    color: "#b34d4d",
    stroke: "#963c3b",
  },
  banana: {
    name: "Бананы",
    singular: "Банан",
    color: "#b99b32",
    stroke: "#796113",
  },
  pear: {
    name: "Груши",
    singular: "Груша",
    color: "#748344",
    stroke: "#3d6836",
  },
  orange: {
    name: "Апельсины",
    singular: "Апельсин",
    color: "#da853a",
    stroke: "#a34614",
  },
};
const dateFormat = new Intl.DateTimeFormat("ru-RU", {
  dateStyle: "short",
  timeStyle: "short",
  timeZone: "Europe/Moscow",
});
let current = null;
let photo = null;
let busy = false;

function element(tag, value, cssClass) {
  const node = document.createElement(tag);
  if (value !== undefined) node.textContent = value;
  if (cssClass) node.className = cssClass;
  return node;
}

async function api(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) {
    const message = await response.json().catch(() => ({}));
    throw new Error(message.detail || `Ошибка запроса (${response.status})`);
  }
  return response.json();
}

function status(message, error = false) {
  byId("status").textContent = message;
  byId("status").toggleAttribute("data-error", error);
}

function showCounts(counts) {
  byId("stats").replaceChildren(
    ...Object.entries(classes).map(([label, fruit]) => {
      const row = element("div", undefined, "stat");
      const swatch = element("span", undefined, "swatch");
      swatch.setAttribute("aria-hidden", "true");
      swatch.style.setProperty("--fruit-color", fruit.color);
      const caption = element("span");
      caption.append(
        element("span", fruit.name, "fruit-name"),
        element("small", label, "fruit-code"),
      );
      row.append(swatch, caption, element("b", counts?.[label] ?? "—"));
      return row;
    }),
  );
}

function draw() {
  const canvas = byId("canvas");
  const ctx = canvas.getContext("2d");
  ctx.drawImage(photo, 0, 0);
  if (!byId("boxes").checked) return;
  const scale = Math.max(0.55, Math.max(current.width, current.height) / 800);
  ctx.font = `600 ${14 * scale}px Arial`;
  ctx.lineWidth = 2.5 * scale;
  for (const detection of current.detections) {
    const [left, top, right, bottom] = detection.bbox;
    const { singular, stroke } = classes[detection.label];
    const label = `${singular} · ${(detection.confidence * 100).toFixed(1)}%`;
    const width = ctx.measureText(label).width + 10 * scale;
    const height = 22 * scale;
    const x = Math.max(0, Math.min(left, current.width - width));
    const y =
      top >= height ? top - height : Math.min(top, current.height - height);
    ctx.strokeStyle = ctx.fillStyle = stroke;
    ctx.strokeRect(left, top, right - left, bottom - top);
    ctx.fillRect(x, y, width, height);
    ctx.fillStyle = "white";
    ctx.fillText(label, x + 5 * scale, y + height - 5 * scale);
  }
}

function showDetails(detections) {
  byId("object-panel").hidden = !detections.length;
  byId("object-count").textContent = detections.length;
  const table = element("table");
  const headings = table.createTHead().insertRow();
  for (const title of ["Класс", "Уверенность", "Рамка (x₁, y₁, x₂, y₂), px"])
    headings.append(element("th", title));
  const body = table.createTBody();
  for (const d of detections) {
    const row = body.insertRow();
    for (const value of [
      classes[d.label].singular,
      `${(d.confidence * 100).toFixed(1)}%`,
      d.bbox.join(", "),
    ])
      row.insertCell().textContent = value;
  }
  byId("details").replaceChildren(table);
}

async function display(scene, saved) {
  const image = new Image();
  image.src = scene.image_url;
  await image.decode();
  photo = image;
  current = scene;
  const canvas = byId("canvas");
  canvas.width = scene.width;
  canvas.height = scene.height;
  canvas.hidden = false;
  byId("placeholder").hidden = true;
  byId("boxes").disabled = !scene.detections.length;
  byId("boxes").checked = true;
  draw();
  showCounts(scene.counts);
  showDetails(scene.detections);
  byId("total").textContent = scene.detections.length;
  byId("filename").textContent = scene.filename;
  byId("meta").textContent =
    `${scene.width} × ${scene.height} · ${scene.elapsed_seconds.toLocaleString("ru-RU")} с`;
  byId("save").disabled = saved;
  byId("save-label").textContent = saved
    ? "Сцена сохранена"
    : "Сохранить сцену";
  byId("export").hidden = !saved;
  byId("export").href = `/api/scenes/${scene.id}/export`;
  const message = scene.detections.length
    ? "Обработка завершена."
    : "Обработка завершена. Целевые плоды не найдены.";
  status(
    saved
      ? "Запись из истории · " +
          dateFormat.format(new Date(scene.created_at)) +
          " МСК"
      : message,
  );
}

async function task(operation) {
  if (busy) return;
  busy = true;
  byId("file").disabled = byId("demo").disabled = true;
  try {
    await operation();
  } catch (error) {
    status(error.message, true);
  } finally {
    busy = false;
    byId("file").disabled = byId("demo").disabled = false;
    byId("file").value = "";
  }
}

async function analyze(file) {
  byId("save").disabled = true;
  byId("export").hidden = true;
  status("Локальная модель обрабатывает фотографию…");
  const data = new FormData();
  data.append("file", file);
  const scene = await api("/api/analyze", { method: "POST", body: data });
  await display(scene, false);
}

async function history() {
  const scenes = await api("/api/scenes");
  const list = byId("history");
  list.replaceChildren();
  byId("archive-count").textContent = scenes.length;
  for (const scene of scenes) {
    const button = element("button");
    const thumb = new Image();
    thumb.loading = "lazy";
    thumb.alt = "";
    thumb.src = scene.image_url;
    const caption = element("span");
    caption.append(
      element("b", scene.filename),
      element(
        "small",
        `${dateFormat.format(new Date(scene.created_at))} МСК · плодов ${scene.detections.length}`,
      ),
    );
    button.append(thumb, caption);
    button.onclick = () =>
      task(async () => {
        await display(scene, true);
        byId("analysis").scrollIntoView();
      });
    list.append(button);
  }
  if (!scenes.length)
    list.append(
      element("p", "Здесь появятся сцены, которые вы сохраните.", "empty"),
    );
}

byId("file").onchange = (event) => {
  const file = event.target.files[0];
  if (file) task(() => analyze(file));
};
byId("demo").onclick = () =>
  task(async () => {
    const response = await fetch("/demo.jpg");
    if (!response.ok) throw new Error("Не удалось открыть пример.");
    await analyze(
      new File([await response.blob()], "table.jpg", { type: "image/jpeg" }),
    );
  });
byId("save").onclick = () =>
  task(async () => {
    await api(`/api/scenes/${current.id}/save`, { method: "POST" });
    byId("save").disabled = true;
    byId("save-label").textContent = "Сцена сохранена";
    byId("export").hidden = false;
    status("Сцена сохранена в истории.");
    await history();
  });
byId("boxes").onchange = draw;
showCounts(null);
history().catch((error) => status(error.message, true));

function updateNavigation() {
  const section = location.hash === "#archive" ? "#archive" : "#analysis";
  for (const link of document.querySelectorAll("nav a")) {
    if (link.hash === section) link.setAttribute("aria-current", "location");
    else link.removeAttribute("aria-current");
  }
}
window.addEventListener("hashchange", updateNavigation);
updateNavigation();
