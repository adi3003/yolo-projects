// Small helpers shared by the page. No framework needed.
const $ = (id) => document.getElementById(id);

function setStatus(text, kind = "") {
  const box = $("status");
  box.textContent = text;
  box.className = "status " + kind;
}

// Call the API and turn error replies into readable messages.
async function callApi(url, options) {
  const reply = await fetch(url, options);
  if (!reply.ok) {
    let message = "Something went wrong. Please try again.";
    try {
      const detail = (await reply.json()).detail;
      if (typeof detail === "string") message = detail;
    } catch { /* the reply was not JSON */ }
    throw new Error(message);
  }
  return reply;
}

// Let the user pick a file, drop it, or load a sample.
function setupDrop(dropId, onFile) {
  const drop = $(dropId);
  const input = drop.querySelector("input[type=file]");
  input.addEventListener("change", () => { if (input.files[0]) onFile(input.files[0]); input.value = ""; });
  ["dragenter", "dragover"].forEach((n) => drop.addEventListener(n, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((n) => drop.addEventListener(n, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (e) => { if (e.dataTransfer.files[0]) onFile(e.dataTransfer.files[0]); });
}

async function loadSample(name) {
  const reply = await callApi("/samples/" + encodeURIComponent(name));
  const blob = await reply.blob();
  return new File([blob], name, { type: blob.type });
}

function download(name, content, type = "text/plain") {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(content instanceof Blob ? content : new Blob([content], { type }));
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}
