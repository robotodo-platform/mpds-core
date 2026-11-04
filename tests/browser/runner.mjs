// Real Chromium/Firefox integration for production C++ typed video codec/Dataset.
// JavaScript is a browser launcher and WASM transport only, not an MPDS binding.
// Assertions about frames, timestamps and lifecycle execute in C++.
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { createRequire } from "node:module";
import { createServer } from "node:http";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { test } from "node:test";

const require = createRequire(import.meta.url);
const browserName = process.env.MPDS_WEB_BROWSER || "chromium";
const codecFile = process.env.MPDS_WASM_BROWSER_MODULE;
const datasetFile = process.env.MPDS_DATASET_WASM_MODULE;
if (!codecFile || !datasetFile) throw new Error("C++ Emscripten test fixtures required");
const files = new Map([
  ["/webcodecs.mjs", readFileSync(fileURLToPath(new URL("../../src/codecs/av_webcodecs/webcodecs.mjs", import.meta.url)))],
  ["/codec-wasm.mjs", readFileSync(codecFile)],
  ["/codec-wasm.wasm", readFileSync(codecFile.replace(/\.mjs$/, ".wasm"))],
  ["/dataset-wasm.mjs", readFileSync(datasetFile)],
  ["/dataset-wasm.wasm", readFileSync(datasetFile.replace(/\.mjs$/, ".wasm"))],
]);
const server = createServer((req, res) => {
  const data = files.get(req.url);
  if (data) {
    res.writeHead(200, { "content-type": req.url.endsWith(".wasm") ?
      "application/wasm" : "text/javascript" });
    res.end(data);
  } else {
    res.writeHead(200, { "content-type": "text/html" });
    res.end("<!doctype html><title>C++ WebCodecs integration</title>");
  }
});
function run(executable, args) {
  const result = spawnSync(executable, args, { encoding: "utf8", maxBuffer: 16 << 20 });
  assert.equal(result.status, 0, executable + ": " + result.stderr);
  return result.stdout;
}
function dump(d) {
  return [...Buffer.from(d.split("\n").filter(line => /^[a-f\d]{8}:/.test(line))
    .map(line => line.slice(10).split(/ {2,}/, 1)[0].replace(/\s/g, "")).join(""), "hex")];
}
function avcCodecString(description) {
  return "avc1." + description.slice(1, 4)
    .map(value => value.toString(16).padStart(2, "0")).join("");
}
function fixture(bframes, count, openGop = false, width = 64, height = 64) {
  const dir = mkdtempSync(join(tmpdir(), "mpds-native-browser-"));
  try {
    const mp4 = join(dir, "source.mp4");
    run("ffmpeg", ["-v", "error", "-y", "-f", "lavfi",
      "-i", `testsrc2=size=${width}x${height}:rate=25`, "-frames:v", String(count),
      "-an", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
      "-profile:v", bframes ? "main" : "baseline",
      "-x264-params", "bframes=" + bframes + ":keyint=8:min-keyint=8:scenecut=0:open-gop=" +
        Number(openGop), mp4]);
    const probe = JSON.parse(run("ffprobe", ["-v", "error", "-select_streams", "v:0",
      "-show_data", "-show_entries", "stream=extradata:packet=pts_time,dts_time,data",
      "-show_packets", "-show_streams", "-of", "json", mp4]));
    const description = dump(probe.streams[0].extradata);
    const nalBytes = (description[4] & 3) + 1;
    function isIdr(data) {
      let offset = 0;
      while (offset + nalBytes <= data.length) {
        let length = 0;
        for (let j = 0; j < nalBytes; ++j) length = length * 256 + data[offset++];
        if (!length || offset + length > data.length)
          throw new Error("invalid H.264 packet length");
        if ((data[offset] & 31) === 5) return true;
        offset += length;
      }
      return false;
    }
    const packets = probe.packets.map(p => {
      const data = dump(p.data);
      return { data, pts: Math.round(Number(p.pts_time) * 1e6),
        dts: Math.round(Number(p.dts_time) * 1e6), key: isIdr(data) };
    });
    assert.equal(packets.length, count);
    const raw = join(dir, "reference.i420");
    run("ffmpeg", ["-v", "error", "-y", "-i", mp4, "-pix_fmt", "yuv420p",
      "-f", "rawvideo", raw]);
    const bytes = readFileSync(raw);
    const imageSize = width * height + 2 * Math.ceil(width / 2) * Math.ceil(height / 2);
    assert.equal(bytes.length, count * imageSize);
    const reference = Array.from({ length: count }, (_, i) =>
      [...bytes.subarray(i * imageSize, (i + 1) * imageSize)]);
    return { description, packets, reference, width, height,
      codec: avcCodecString(description), mp4: [...readFileSync(mp4)] };
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

function av1Fixture(count = 24, width = 64, height = 64) {
  const dir = mkdtempSync(join(tmpdir(), "mpds-cpp-av1-"));
  try {
    const filename = join(dir, "av1.mp4");
    run("ffmpeg", ["-v", "error", "-y", "-f", "lavfi",
      "-i", `testsrc=size=${width}x${height}:rate=25`, "-frames:v", String(count),
      "-an", "-c:v", "libaom-av1", "-cpu-used", "8", "-row-mt", "1",
      "-g", "8", "-pix_fmt", "yuv420p", filename]);
    const probe = JSON.parse(run("ffprobe", ["-v", "error", "-select_streams", "v:0",
      "-show_data", "-show_entries", "stream=extradata:packet=pts_time,dts_time,data,flags",
      "-show_packets", "-show_streams", "-of", "json", filename]));
    const description = dump(probe.streams[0].extradata);
    if (description.length < 4 || description[0] !== 0x81)
      throw new Error("AV1 reference lacks av1C");
    const packets = probe.packets.map(p => ({
      data: dump(p.data), pts: Math.round(Number(p.pts_time) * 1e6),
      dts: Math.round(Number(p.dts_time) * 1e6),
      key: p.flags.includes("K"),
    }));
    assert.equal(packets.length, count);
    const raw = join(dir, "av1.i420");
    run("ffmpeg", ["-v", "error", "-y", "-i", filename,
      "-pix_fmt", "yuv420p", "-f", "rawvideo", raw]);
    const data = readFileSync(raw);
    const size = width * height + 2 * Math.ceil(width / 2) * Math.ceil(height / 2);
    assert.equal(data.length, count * size);
    return { description, packets, width, height, mp4: [...readFileSync(filename)],
      reference: Array.from({ length: count }, (_, i) =>
        [...data.subarray(i * size, (i + 1) * size)]) };
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

function hevcFixture(count = 24) {
  const dir = mkdtempSync(join(tmpdir(), "mpds-cpp-hevc-"));
  try {
    const filename = join(dir, "hevc.mp4");
    run("ffmpeg", ["-v", "error", "-y", "-f", "lavfi",
      "-i", "testsrc2=size=64x64:rate=25", "-frames:v", String(count),
      "-an", "-c:v", "libx265", "-preset", "ultrafast",
      "-x265-params", "log-level=error:pools=none:open-gop=0:keyint=8",
      "-tag:v", "hvc1", "-pix_fmt", "yuv420p", filename]);
    const probe = JSON.parse(run("ffprobe", ["-v", "error", "-select_streams", "v:0",
      "-show_data", "-show_entries", "stream=extradata:packet=pts_time,dts_time,data,flags",
      "-show_packets", "-show_streams", "-of", "json", filename]));
    const description = dump(probe.streams[0].extradata);
    if (description.length < 23 || description[0] !== 1)
      throw new Error("HEVC reference lacks hvcC");
    const packets = probe.packets.map(p => ({
      data: dump(p.data), pts: Math.round(Number(p.pts_time) * 1e6),
      dts: Math.round(Number(p.dts_time) * 1e6),
      key: p.flags.includes("K"),
    }));
    assert.equal(packets.length, count);
    const raw = join(dir, "hevc.i420");
    run("ffmpeg", ["-v", "error", "-y", "-i", filename,
      "-pix_fmt", "yuv420p", "-f", "rawvideo", raw]);
    const data = readFileSync(raw), size = 64 * 64 * 3 / 2;
    assert.equal(data.length, count * size);
    return { description, packets, mp4: [...readFileSync(filename)],
      reference: Array.from({ length: count }, (_, i) =>
        [...data.subarray(i * size, (i + 1) * size)]) };
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

async function nativeTest({ mode, input }) {
  const { default: createCodec } = await import("/codec-wasm.mjs");
  const { default: createDataset } = await import("/dataset-wasm.mjs");
  const { installMPDSWebCodecs } = await import("/webcodecs.mjs");
  const wasm = await (mode === "dataset" ? createDataset : createCodec)({ noInitialRun: true });
  installMPDSWebCodecs(wasm);
  const referenceOffset = mode === "negative_pts" || mode === "encode_negative" ?
    -400000 : 0;
  function transfer(bytes, name, ...args) {
    const arr = new Uint8Array(bytes);
    const ptr = wasm._malloc(arr.length || 1);
    if (!ptr) throw new Error("WASM memory allocation failed");
    try {
      wasm.HEAPU8.set(arr, ptr);
      return wasm[name](ptr, arr.length, ...args);
    } finally { wasm._free(ptr); }
  }
  function withCString(value, callback) {
    const bytes = new TextEncoder().encode(value + "\0");
    const ptr = wasm._malloc(bytes.length);
    if (!ptr) throw new Error("WASM string allocation failed");
    wasm.HEAPU8.set(bytes, ptr);
    try { return callback(ptr); } finally { wasm._free(ptr); }
  }
  let codecString = mode === "dataset" ? input.codec :
    wasm.UTF8ToString(transfer(input.mp4, "_mpds_wasm_mp4_codec_string"));
  if (!codecString) throw new Error("MP4 did not provide a codec string");
  if (mode === "hevc") {
    const codec = codecString;
    // Probe the EXACT codec profile/level that C++ will configure.
    // Only an explicit supported:false is a skip; errors and timeouts fail.
    const support = await Promise.race([
      VideoDecoder.isConfigSupported({
        codec,
        // Firefox 153 leaves isConfigSupported pending for ArrayBufferView
        // descriptions (including H.264). ArrayBuffer works in both browsers.
        description: new Uint8Array(input.description).buffer,
        codedWidth: 64, codedHeight: 64,
      }),
      new Promise((_, reject) => setTimeout(() =>
        reject(new Error(`HEVC ${codec} capability probe timed out after 3000 ms`)), 3000)),
    ]);
    if (support?.supported === false)
      return { unsupported: true, reason: `HEVC ${codec} explicitly unsupported` };
    if (support?.supported !== true)
      throw new Error(`HEVC ${codec} capability probe returned an invalid result`);
  }
  function ok(result, operation) {
    if (result < 0) throw new Error("C++ " + operation + " failed");
  }
  async function wait(poll, operation) {
    const started = performance.now();
    for (;;) {
      const result = poll();
      ok(result, operation);
      if (result === 1) return;
      if (performance.now() - started > 20000)
        throw new Error("C++ " + operation + " timed out");
      await new Promise(resolve => setTimeout(resolve, 2));
    }
  }
  if (mode === "dataset") {
    ok(withCString(codecString, codec =>
      transfer(input.description, "_mpds_dataset_begin", codec, 64, 64)), "Dataset begin");
    try {
      for (const p of input.packets)
        ok(transfer(p.data, "_mpds_dataset_packet", p.pts, p.dts, Number(p.key)),
          "Dataset packet");
      ok(wasm._mpds_dataset_open(), "Dataset open");
      await wait(() => wasm._mpds_dataset_open_poll(), "Dataset open");
      for (let i = 0; i < input.reference.length; ++i)
        ok(transfer(input.reference[i], "_mpds_dataset_expect", i * 40000), "reference");
      for (const i of [0, 7, 2, 11, 5, 23, 16, 38, 24, 47, 32, 40, 8, 41, 31, 24, 47]) {
        ok(wasm._mpds_dataset_request(i * 40000), "Dataset request");
        await wait(() => wasm._mpds_dataset_poll(), "Dataset read");
      }
      return { passed: true };
    } finally { wasm._mpds_dataset_close(); }
  }
  function openDecoderFromEncoded(description) {
    const operation = mode === "av1" ? "_mpds_wasm_open_av1" :
      mode === "hevc" ? "_mpds_wasm_open_hevc" :
      mode === "decode_image" || mode === "encode_image" ?
        "_mpds_wasm_open_image" : "_mpds_wasm_open";
    ok(withCString(codecString, codec => transfer(description, operation, codec,
      input.width || 64, input.height || 64)), "decoder open");
  }
  function openDecoder() { openDecoderFromEncoded(input.description); }
  function references(source = input) {
    for (let i = 0; i < source.reference.length; ++i)
      ok(transfer(source.reference[i], "_mpds_wasm_expect",
        i * 40000 + referenceOffset), "expected frame");
  }
  function submit(p) {
    return transfer(p.data, "_mpds_wasm_submit",
      p.pts + (mode === "negative_pts" ? referenceOffset : 0), Number(p.key));
  }
  async function finish(count, resets) {
    ok(wasm._mpds_wasm_finish(), "decoder finish");
    await wait(() => {
      ok(wasm._mpds_wasm_drain(), "decoder drain");
      return wasm._mpds_wasm_drained();
    }, "decoder EOS");
    ok(wasm._mpds_wasm_verify_decoder(count, resets), "decoder assertions");
  }
  if (mode === "encode" || mode === "encode_image" || mode === "encode_negative" ||
      mode === "encode_reconfigure") {
    ok(wasm._mpds_wasm_encoder_open(64, 64, 500000, 25), "encoder open");
    try {
      for (let i = 0; i < input.reference.length; ++i) {
        if (mode === "encode_reconfigure" && i === 24)
          ok(wasm._mpds_wasm_encoder_reconfigure(850000), "ordered bitrate reconfigure");
        ok(transfer(input.reference[i], mode === "encode_image" ?
          "_mpds_wasm_encoder_submit_image" : "_mpds_wasm_encoder_submit",
          i * 40000 + referenceOffset, Number(i === 0)), "encoder submit");
      }
      ok(wasm._mpds_wasm_encoder_finish(), "encoder finish");
      await wait(() => {
        ok(wasm._mpds_wasm_encoder_drain(), "encoder drain");
        return wasm._mpds_wasm_encoder_drained();
      }, "encoder EOS");
      const size = wasm._mpds_wasm_encoder_avcc_size();
      if (size < 7) throw new Error("missing C++ encoder avcC");
      const ptr = wasm._mpds_wasm_encoder_avcc_ptr();
      const avcc = wasm.HEAPU8.slice(ptr, ptr + size);
      const encodedCodec = wasm._mpds_wasm_encoder_codec_string();
      if (!encodedCodec) throw new Error("missing C++ encoder codec string");
      codecString = wasm.UTF8ToString(encodedCodec);
      const packets = Array.from({ length: input.reference.length }, (_, i) => {
        const size = wasm._mpds_wasm_encoder_packet_size(i);
        if (size < 1) throw new Error("encoded frame missing");
        const address = wasm._mpds_wasm_encoder_packet_ptr(i);
        return { data: wasm.HEAPU8.slice(address, address + size),
          pts: wasm._mpds_wasm_encoder_packet_pts(i),
          key: wasm._mpds_wasm_encoder_packet_key(i) };
      });
      if (mode === "encode_reconfigure") {
        if (wasm._mpds_wasm_encoder_config_updates() !== 2)
          throw new Error("decoder config missing at the browser reconfiguration boundary");
        const seen = new Set();
        for (let i = 0; i < packets.length; ++i) {
          const pts = packets[i].pts;
          if (pts < 0 || pts >= packets.length * 40000 || pts % 40000 ||
              seen.has(pts) || (i < 24) !== (pts < 24 * 40000))
            throw new Error("browser reconfiguration lost or crossed the segment boundary");
          seen.add(pts);
        }
        if (seen.size !== packets.length)
          throw new Error("browser reconfiguration omitted encoded frames");
        if (!packets[24].key)
          throw new Error("reconfigured browser encoder did not start a key frame");
        return { passed: true };
      }
      openDecoderFromEncoded(avcc);
      wasm._mpds_wasm_set_mae_tolerance(25);
      references();
      for (const packet of packets) ok(submit(packet), "encoded packet decode");
      await finish(input.reference.length, 0);
      return { passed: true };
    } finally {
      wasm._mpds_wasm_close();
      wasm._mpds_wasm_encoder_close();
    }
  }

  openDecoder();
  try {
    if (mode === "reconfigure") {
      references();
      for (const p of input.packets) ok(submit(p), "original decoder packet");
      await finish(input.reference.length, 0);
      const updated = input.alternate;
      const updatedCodec = wasm.UTF8ToString(
        transfer(updated.mp4, "_mpds_wasm_mp4_codec_string"));
      ok(withCString(updatedCodec, codec =>
        transfer(updated.description, "_mpds_wasm_reconfigure", codec, 64, 64)),
        "C++ reset and H.264 profile reconfiguration");
      references(updated);
      for (const p of updated.packets) ok(submit(p), "reconfigured decoder packet");
      await finish(updated.reference.length, 1);
      return { passed: true };
    }
    if (mode === "destroy") {
      // Use timestamps outside the subsequent generation's range.
      // A stale callback cannot masquerade as a correctly decoded frame.
      for (const [i, p] of input.packets.slice(0, 5).entries())
        ok(submit({ ...p, pts: 10_000_000 + i * 40000 }), "pre-destroy submit");
      wasm._mpds_wasm_close();
      openDecoder();
    }
    references();
    let resets = 0;
    if (mode === "malformed_avc") {
      ok(wasm._mpds_wasm_submit_malformed_avc(), "queue malformed AVC");
      await wait(() => wasm._mpds_wasm_check_failed(), "asynchronous malformed AVC rejection");
      ok(wasm._mpds_wasm_reset_decoder(), "reset after malformed AVC");
      ++resets;
    }
    if (mode === "reset") {
      for (let i = 0; i < 15; ++i) {
        ok(submit({ ...input.packets[0], pts: 20_000_000 + i * 40000 }),
          "pre-reset packet");
        ok(wasm._mpds_wasm_reset_decoder(), "reset with pending output");
        resets++;
      }
    }
    if (mode === "failure") {
      ok(submit(input.packets[0]), "first packet");
      ok(submit(input.packets[0]), "queued duplicate packet");
      await wait(() => wasm._mpds_wasm_check_failed(), "asynchronous duplicate PTS rejection");
      ok(wasm._mpds_wasm_reset_decoder(), "recover after failure");
      ++resets;
    }
    for (const p of input.packets) ok(submit(p), "decoder submit");
    await finish(input.reference.length, resets);
    return { passed: true };
  } finally { wasm._mpds_wasm_close(); }
}

async function inBrowser(testInput) {
  let browser, driver;
  await new Promise(resolve => server.listen(0, "127.0.0.1", resolve));
  try {
    const url = "http://127.0.0.1:" + server.address().port + "/";
    if (browserName === "firefox") {
      const selenium = require(process.env.MPDS_SELENIUM_MODULE || "selenium-webdriver");
      const firefox = require((process.env.MPDS_SELENIUM_MODULE ||
        "selenium-webdriver") + "/firefox");
      driver = await new selenium.Builder().forBrowser("firefox")
        .setFirefoxOptions(new firefox.Options().addArguments("-headless"))
        .setFirefoxService(new firefox.ServiceBuilder(process.env.MPDS_GECKODRIVER))
        .build();
      await driver.manage().setTimeouts({ script: 65000 });
      await driver.get(url);
      const script = "const done=arguments[arguments.length-1];" +
        "(" + nativeTest.toString() + ")(arguments[0]).then(done,e=>done({error:String(e)}));";
      const result = await driver.executeAsyncScript(script, testInput);
      if (result.error) throw new Error(result.error);
      return result;
    }
    if (browserName !== "chromium") throw new Error("unknown browser");
    const { chromium } = require(process.env.MPDS_PLAYWRIGHT_MODULE || "playwright");
    const options = { headless: true, args: ["--no-sandbox"] };
    if (process.env.MPDS_CHROMIUM_EXECUTABLE)
      options.executablePath = process.env.MPDS_CHROMIUM_EXECUTABLE;
    browser = await chromium.launch(options);
    const page = await browser.newPage();
    page.on("console", message => {
      if (message.type() === "error") console.error("Chromium:", message.text());
    });
    page.on("pageerror", error => console.error("Chromium page:", String(error)));
    await page.goto(url);
    return await page.evaluate(nativeTest, testInput);
  } finally {
    server.closeAllConnections();
    await new Promise(resolve => server.close(resolve));
    if (driver) await driver.quit();
    if (browser) await browser.close();
  }
}

for (const [label, mode, bframes] of [
  ["decode B=0", "decode", 0],
  ["decode B=2", "decode", 2],
  ["signed negative presentation timestamps", "negative_pts", 2],
  ["typed Image decode", "decode_image", 2],
  ["reset and negotiate different H.264 headers", "reconfigure", 0],
  ["reset pending B=2", "reset", 2],
  ["duplicate timestamp error/recovery", "failure", 0],
  ["malformed H.264 packet rejection/recovery", "malformed_avc", 0],
  ["destroy pending decoder", "destroy", 2],
  ["encode C++ and decode C++", "encode", 0],
  ["typed Image encode and decode", "encode_image", 0],
  ["encoder ordered bitrate reconfiguration", "encode_reconfigure", 0],
  ["encoder and decoder with signed negative timestamps", "encode_negative", 0],
  ["Dataset mixed tracks open-GOP seeks", "dataset", 2],
]) {
  test(browserName + " C++ " + label, { timeout: 90000 }, async () => {
    const input = fixture(bframes, 48, mode === "dataset");
    if (mode === "reconfigure") input.alternate = fixture(2, 48);
    const result = await inBrowser({ mode, input });
    assert.equal(result.passed, true);
  });
}

test(browserName + " C++ H.264 cropped 66x50 B=2 frames", { timeout: 90000 }, async () => {
  const result = await inBrowser({ mode: "decode_image",
    input: fixture(2, 48, false, 66, 50) });
  assert.equal(result.passed, true);
});

test(browserName + " C++ real AV1 MP4 OBU decode", { timeout: 90000 }, async () => {
  const result = await inBrowser({ mode: "av1", input: av1Fixture(24) });
  assert.equal(result.passed, true);
});
test(browserName + " C++ odd 65x49 AV1 I420 frames", { timeout: 90000 }, async () => {
  const result = await inBrowser({ mode: "av1", input: av1Fixture(24, 65, 49) });
  assert.equal(result.passed, true);
});

test(browserName + " C++ real HEVC MP4 hvcC decode", { timeout: 90000 }, async t => {
  const result = await inBrowser({ mode: "hevc", input: hevcFixture(24) });
  if (result.unsupported) {
    t.skip(result.reason || "real browser does not advertise HEVC decoder support");
    return;
  }
  assert.equal(result.passed, true);
});

for (const [label, mode, bframes, count] of [
  ["240-frame B=2 decode queue/EOS stress", "decode", 2, 240],
  ["180-frame browser encoder queue/EOS stress", "encode", 0, 180],
  ["240-frame pending decoder destruction", "destroy", 2, 240],
]) {
  test(browserName + " C++ " + label, { timeout: 90000 }, async () => {
    const result = await inBrowser({ mode, input: fixture(bframes, count) });
    assert.equal(result.passed, true);
  });
}
