import { spawn } from "node:child_process";
import { mkdtempSync, readFileSync } from "node:fs";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { extname, join } from "node:path";

const [build = "build-web", browser = "google-chrome"] = process.argv.slice(2);
const TIMEOUT_MS = 180000;
const types = { ".html": "text/html", ".js": "text/javascript", ".wasm": "application/wasm" };

const server = createServer((request, response) => {
  const path = new URL(request.url, "http://localhost").pathname;
  try {
    const body = readFileSync(join(build, path));
    response.writeHead(200, { "Content-Type": types[extname(path)] ?? "application/octet-stream" });
    response.end(body);
  } catch {
    response.writeHead(404).end();
  }
});
await new Promise((done) => server.listen(0, "127.0.0.1", done));

const chrome = spawn(
  browser,
  [
    "--headless=new",
    "--no-sandbox",
    "--enable-unsafe-webgpu",
    "--enable-unsafe-swiftshader",
    "--use-webgpu-adapter=swiftshader",
    "--remote-debugging-port=0",
    `--user-data-dir=${mkdtempSync(join(tmpdir(), "stratus-web-"))}`,
    "about:blank",
  ],
  { stdio: ["ignore", "ignore", "pipe"] },
);

function finish(code, message) {
  console.log(message);
  chrome.kill();
  server.close();
  process.exit(code);
}
setTimeout(() => finish(1, "timed out"), TIMEOUT_MS);
chrome.on("error", (error) => finish(1, error.message));

const port = await new Promise((done) => {
  let log = "";
  chrome.stderr.on("data", (chunk) => {
    log += chunk;
    const found = log.match(/DevTools listening on ws:\/\/[^:]+:(\d+)/);
    if (found) done(found[1]);
  });
});
const targets = await (await fetch(`http://127.0.0.1:${port}/json`)).json();
const socket = new WebSocket(targets.find((target) => target.type === "page").webSocketDebuggerUrl);
await new Promise((done) => (socket.onopen = done));

let id = 0;
const send = (method, params = {}) => socket.send(JSON.stringify({ id: ++id, method, params }));
socket.onmessage = ({ data }) => {
  const { method, params } = JSON.parse(data);
  if (method === "Runtime.exceptionThrown")
    finish(1, params.exceptionDetails.exception?.description ?? params.exceptionDetails.text);
  if (method !== "Runtime.consoleAPICalled") return;
  const text = params.args.map((arg) => arg.value ?? arg.description).join(" ");
  console.log(text);
  if (text.startsWith("EXIT ")) finish(text === "EXIT 0" ? 0 : 1, text);
};
send("Runtime.enable");
send("Page.enable");
send("Page.navigate", { url: `http://127.0.0.1:${server.address().port}/render_test.html` });
