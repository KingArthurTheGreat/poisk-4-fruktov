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
  lemon: {name: "Лимоны", singular: "Лимон", color: "#bfa51e", stroke: "#897008"},
  mandarin: {name: "Мандарины", singular: "Мандарин", color: "#dc7432", stroke: "#c05219"},
  persimmon: {name: "Хурма", singular: "Хурма", color: "#b65e44", stroke: "#914125"},
};
// Словарь приходит от сервера: те же ID используются в API и при обучении.
for (const [label, info] of Object.entries(classCatalog)) {
  if (!classes[label]) {
    const hue = info.id * 137.5 % 360;
    classes[label] = {name: info.singular, singular: info.singular,
      color: `hsl(${hue} 45% 45%)`, stroke: `hsl(${hue} 55% 30%)`};
  }
}
const dateFormat = new Intl.DateTimeFormat("ru-RU", {
  dateStyle: "short",
  timeStyle: "short",
  timeZone: "Europe/Moscow",
});
let current = null;
let photo = null;
let busy = false;
let savedScene = false;
let edited = false;
let adding = false;
let drag = null;
const fractions = new Map([[1, "1"], [0.75, "¾"], [0.5, "½"], [0.25, "¼"], [0.1, "0,1"]]);
const amount = new Intl.NumberFormat("ru-RU", {maximumFractionDigits: 2});
const total = (scene) => Object.values(scene.counts).reduce((a,b) => a+b, 0);
const certainty = (d) => d.confidence == null ? "вручную" : (d.confidence * 100).toFixed(1) + "%";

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

function showMass(scene) {
  const averages = scene.config?.average_mass_g;
  byId("mass-row").style.display = averages ? "" : "none";
  byId("mass-row").hidden = !averages;
  const reference = scene.config?.nutrition_per_100g;
  byId("nutrition").hidden = !(averages && reference);
  if (averages && reference) {
    const nutrient = key => Object.entries(scene.counts).reduce(
      (sum, [label, count]) => sum + count * averages[label] * reference[label][key] / 100, 0
    );
    byId("energy").textContent = amount.format(nutrient("kcal")) + " ккал";
    byId("macros").textContent = [["Белки", "protein_g"], ["Жиры", "fat_g"], ["Углеводы", "carbs_g"]]
      .map(([name, key]) => name + " " + amount.format(nutrient(key)) + " г").join(" · ");
  }
  if (!averages) return;
  const grams = Object.entries(scene.counts).reduce((sum, [label, count]) => sum + count * averages[label], 0);
  byId("mass").textContent = amount.format(grams) + " г";
  byId("mass-row").title = Object.entries(averages).map(([label, grams]) => classCatalog[label].singular + " · " + grams + " г").join(", ");
}
function showCounts(counts) {
  byId("stats").replaceChildren(
    ...Object.entries(classes).filter(([label]) => counts ? label in counts : classCatalog[label].id <= 5).map(([label, fruit]) => {
      const row = element("div", undefined, "stat");
      const swatch = element("span", undefined, "swatch");
      swatch.setAttribute("aria-hidden", "true");
      swatch.style.setProperty("--fruit-color", fruit.color);
      const caption = element("span");
      caption.append(
        element("span", fruit.name, "fruit-name"),
        element("small", label, "fruit-code"),
      );
      row.append(swatch, caption, element("b", counts ? amount.format(counts[label]) : "—"));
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
  const compact = current.detections.length >= 15;
  for (const [index, detection] of current.detections.entries()) {
    const [left, top, right, bottom] = detection.bbox;
    const { singular, stroke } = classes[detection.label];
    const label = compact ? String(index + 1) : `${singular} · ${fractions.get(detection.fraction ?? 1)} · ${certainty(detection)}`;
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
  byId("object-panel").hidden = false;
  byId("edit-marks").hidden = savedScene;
  byId("object-count").textContent = detections.length;
  const table = element("table");
  const headings = table.createTHead().insertRow();
  for (const title of ["Класс", "Уверенность", "Рамка (x₁, y₁, x₂, y₂), px", "Доля"])
    headings.append(element("th", title));
  const body = table.createTBody();
  for (const [index, d] of detections.entries()) {
    const row = body.insertRow();
    for (const value of [
      classes[d.label].singular,
      certainty(d),
      d.bbox.join(", "),
    ])
      row.insertCell().textContent = value;
    if (detections.length >= 15) row.cells[0].dataset.number = index + 1;
    const cell = row.insertCell();
    if (savedScene) {
      cell.textContent = fractions.get(d.fraction ?? 1);
    } else {
      const field = element("select");
      field.setAttribute("aria-label", "Доля " + classes[d.label].singular);
      for (const [value,name] of fractions) field.add(new Option(name,value));
      field.value = d.fraction ?? 1;
      field.onchange = () => { d.fraction = Number(field.value); d.review_fraction = false; updateDraft(); };
      cell.append(field);
      if (d.review_fraction) cell.append(element("small","Сверьте долю","review-note"));
      const remove = element("button","Убрать","remove-mark");
      remove.type = "button";
      remove.onclick = () => { current.detections.splice(current.detections.indexOf(d),1); updateDraft(); };
      row.insertCell().append(remove);
    }
  }
  byId("details").replaceChildren(table);
}

async function display(scene, saved) {
  const image = new Image();
  image.src = scene.image_url;
  await image.decode();
  photo = image;
  current = structuredClone(scene);
  byId("mark-class").replaceChildren(...Object.keys(scene.counts).map(label => {
    const option = element("option", classes[label].singular);
    option.value = label;
    return option;
  }));
  for (const option of byId("mark-class").options) {
    option.disabled = !(option.value in scene.counts);
  }
  if (!(byId("mark-class").value in scene.counts)) byId("mark-class").value = "apple";
  // Индекс связывает рамку с ответом сервера даже после удаления соседней строки.
  if (!saved) current.detections.forEach((d,i) => {d.index = i;});
  savedScene = saved;
  edited = false;
  setAdding(false);
  const canvas = byId("canvas");
  canvas.width = scene.width;
  canvas.height = scene.height;
  canvas.hidden = false;
  byId("placeholder").hidden = true;
  byId("boxes").disabled = !scene.detections.length;
  byId("boxes").checked = true;
  draw();
  showMass(scene);
  showCounts(scene.counts);
  showDetails(current.detections);
  byId("total").textContent = amount.format(total(scene));
  for (const kind of ["raw", "marked"]) {
    const link = byId(kind+"-link"); link.hidden = !saved; link.href = `/api/scenes/${scene.id}/photo/${kind}`;
  }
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
  byId("file").disabled = byId("sample").disabled = byId("demo").disabled = true;
  try {
    await operation();
  } catch (error) {
    status(error.message, true);
  } finally {
    busy = false;
    byId("file").disabled = byId("sample").disabled = byId("demo").disabled = false;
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
        `${dateFormat.format(new Date(scene.created_at))} МСК · плодов ${amount.format(total(scene))}`,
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
const sample = byId("sample");
sample.onchange = () => {
  if (byId("placeholder").hidden) return;
  const preview = document.querySelector("#placeholder img");
  preview.alt = sample.selectedOptions[0].textContent;
  preview.onload = () => {
    byId("meta").textContent = `JPEG · ${preview.naturalWidth} × ${preview.naturalHeight}`;
  };
  preview.src = "/samples/" + encodeURIComponent(sample.value);
  byId("filename").textContent = preview.alt;
};
byId("demo").onclick = () =>
  task(async () => {
    const name = sample.value;
    const response = await fetch("/samples/" + encodeURIComponent(name));
    if (!response.ok) throw new Error("Не удалось открыть пример.");
    await analyze(new File([await response.blob()], name, { type: "image/jpeg" }));
  });
byId("save").onclick = () =>
  task(async () => {
    const options = {method:"POST"};
    if (edited) {
      options.headers = {"Content-Type":"application/json"};
      options.body = JSON.stringify(current.detections.map(d => ({index:d.index??null, class_id:d.class_id, bbox:d.bbox, fraction:d.fraction??1})));
    }
    const scene = await api(`/api/scenes/${current.id}/save`, options);
    await display(scene,true);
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

function setAdding(enabled) {
  adding = enabled; drag = null;
  byId("canvas").classList.toggle("drawing", enabled);
  byId("add-mark").textContent = enabled ? "Отмена" : "Добавить рамку";
}
// После правки сразу обновляем рисунок и суммы. Сервер запишет их по кнопке сохранения.
function updateDraft() {
  edited = true;
  current.counts = Object.fromEntries(Object.keys(current.counts).map(key => [key,0]));
  for (const d of current.detections) current.counts[d.label] += d.fraction ?? 1;
  byId("total").textContent = amount.format(total(current));
  byId("boxes").disabled = !current.detections.length;
  byId("boxes").checked = true;
  showMass(current);
  showCounts(current.counts); showDetails(current.detections); draw();
  status("Подсчёт обновлён. Сохраните сцену для выгрузки.");
}
byId("add-mark").onclick = () => {
  if (savedScene || !current) return;
  setAdding(!adding);
  if (adding) {
    status("На фотографии обведите видимую часть одного плода.");
    byId("canvas").scrollIntoView({block:"center", behavior:"instant"});
  } else draw();
};
const canvas = byId("canvas");
// Размер холста на экране зависит от ширины страницы. Сервер ждёт координаты в пикселях фотографии.
function point(event) {
  const box = canvas.getBoundingClientRect();
  return [Math.max(0, Math.min(canvas.width, (event.clientX-box.left)*canvas.width/box.width)),
          Math.max(0, Math.min(canvas.height, (event.clientY-box.top)*canvas.height/box.height))];
}
canvas.onpointerdown = (e) => {
  if (!adding || busy) return;
  e.preventDefault(); canvas.setPointerCapture(e.pointerId); drag = point(e);
};
canvas.onpointermove = (e) => {
  if (!drag) return;
  draw(); const [x,y] = point(e); const ctx = canvas.getContext("2d");
  ctx.strokeStyle = "#163c29"; ctx.lineWidth = Math.max(2,canvas.width/300);
  ctx.strokeRect(drag[0],drag[1],x-drag[0],y-drag[1]);
};
canvas.onpointerup = (e) => {
  if (!drag) return;
  const [x,y] = point(e), [sx,sy] = drag; drag = null;
  if (Math.abs(x-sx)<2 || Math.abs(y-sy)<2) { draw(); return; }
  const label = byId("mark-class").value;
  current.detections.push({label, class_id:classCatalog[label].id, confidence:null,
    fraction:Number(byId("mark-part").value), bbox:[Math.min(sx,x),Math.min(sy,y),Math.max(sx,x),Math.max(sy,y)].map(Math.round)});
  setAdding(false); updateDraft();
};
canvas.onpointercancel = () => {drag=null; draw();};
