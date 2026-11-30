// Capture a stationary pose from the visible Studio controls and both USB RGB cameras.
const fs = require("node:fs");
const path = require("node:path");
const { spawn } = require("node:child_process");
const { setTimeout: pause } = require("node:timers/promises");

const url = "http://192.168.1.220:18333/control?lang=en&channel=prod";
const root = path.resolve(__dirname, "../..");
const edge = "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe";

async function capture(output, rgbd) {
    fs.mkdirSync(output);
    const profile = path.join(output, "edge-profile");
    const browser = spawn(edge, ["--headless=new", "--no-first-run", "--disable-background-networking",
        "--disable-sync", "--window-size=1600,950", "--remote-debugging-port=0", "--user-data-dir=" + profile, url],
    { windowsHide: true, stdio: "ignore" });
    let socket;
    let camera;
    try {
        const portFile = path.join(profile, "DevToolsActivePort");
        for (let i = 0; i < 100 && !fs.existsSync(portFile); i++) await pause(100);
        const [port] = fs.readFileSync(portFile, "utf8").split(/\r?\n/);
        let tab;
        for (let i = 0; i < 60 && !tab; i++) {
            const pages = await (await fetch(`http://127.0.0.1:${port}/json/list`, { signal: AbortSignal.timeout(3000) })).json();
            tab = pages.find(item => item.type === "page" && item.url === url);
            if (!tab) await pause(150);
        }
        if (!tab) throw new Error("Studio page did not open.");
        socket = new WebSocket(tab.webSocketDebuggerUrl);
        await new Promise((resolve, reject) => { socket.onopen = resolve; socket.onerror = reject; });
        let nextId = 0;
        const request = (method, params) => new Promise((resolve, reject) => {
            const id = ++nextId;
            const timeout = setTimeout(() => reject(new Error(`${method} timed out.`)), 5000);
            socket.onmessage = event => {
                const reply = JSON.parse(event.data);
                if (reply.id !== id) return;
                clearTimeout(timeout);
                if (reply.error || reply.result.exceptionDetails) reject(new Error(`${method} failed.`));
                else resolve(reply.result);
            };
            socket.send(JSON.stringify({ id, method, params }));
        });
        const evaluate = async fn => (await request("Runtime.evaluate", {
            returnByValue: true, expression: `(${fn})()`,
        })).result.value;
        const screenshot = async filename => {
            const { data } = await request("Page.captureScreenshot", { format: "png" });
            fs.writeFileSync(path.join(output, filename), Buffer.from(data, "base64"));
        };

        const read = () => evaluate(() => {
            const lines = document.body.innerText.split(/\n/).map(line => line.trim()).filter(Boolean);
            const after = name => lines[lines.indexOf(name) + 1];
            const values = names => names.map(name => lines.includes(name) && /^-?\d+(\.\d+)?$/.test(after(name))
                ? Number(after(name)) : null);
            const stateLine = lines.find(line => /^State\s*[:：]/.test(line));
            const modeLine = lines.find(line => /^Mode\s*[:：]/.test(line));
            const panel = document.querySelector(".end-effector");
            const slider = panel?.querySelector('[role="slider"][aria-valuemax="850"]');
            return { host_unix_ms: Date.now(),
                state: stateLine ? stateLine.split(/[:：]/, 2)[1].trim() || after(stateLine) : null,
                mode: modeLine?.split(/[:：]/, 2)[1].trim() ?? null,
                joints_deg: values(["J1", "J2", "J3", "J4", "J5", "J6", "J7"]),
                tcp_mm_deg: values(["X", "Y", "Z", "Roll", "Pitch", "Yaw"]),
                end_effector: panel?.querySelector(".effector-select input")?.value ?? null,
                gripper_position_ui: slider?.getAttribute("aria-valuetext") ?? null,
            };
        });
        let pose;
        for (let i = 0; i < 30; i++) {
            pose = await read();
            if (pose.state && pose.joints_deg.every(Number.isFinite)) break;
            await pause(250);
        }
        await screenshot("studio-before.png");
        if (pose.state !== "Normal") throw new Error(`Studio state is ${pose.state}. Stationary capture requires Normal.`);
        // Open only the gripper panel. Its position controls are read without clicking or editing them.
        if (pose.gripper_position_ui === null) {
            await evaluate(() => {
                const more = document.querySelector(".end-effector .gripper-setting .bio-option");
                if (more?.getClientRects().length) more.click();
            });
        }
        const poseFile = path.join(output, "studio-pose.jsonl");
        await screenshot("studio-gripper.png");
        function record(sample) {
            fs.appendFileSync(poseFile, JSON.stringify(sample) + "\n");
            if (sample.state !== "Normal" || !sample.joints_deg.every(Number.isFinite)) {
                throw new Error("Studio stopped reporting a normal measured pose during capture.");
            }
        }
        record(await read());
        // Studio rows keep being recorded while a camera command runs, so the pose is bracketed in time.
        async function runWhileRecording(args, budgetIterations) {
            camera = spawn(path.join(root, ".venv/Scripts/python.exe"), args,
                { cwd: root, windowsHide: true, stdio: "inherit", env: { ...process.env,
                    PYTHONPATH: path.join(root, "logs/camera_sdk") } });
            const finished = new Promise(resolve => {
                camera.on("error", error => resolve({ error }));
                camera.on("close", code => resolve({ code }));
            });
            for (let i = 0; i < budgetIterations; i++) {
                const result = await Promise.race([finished, pause(150)]);
                record(await read());
                if (result) {
                    if (result.error) throw result.error;
                    if (result.code !== 0) throw new Error(`Camera capture failed with status ${result.code}.`);
                    return;
                }
            }
            throw new Error("Camera capture timed out.");
        }
        record(await read());
        await runWhileRecording(["scripts/act_pipeline.py", "cameras", "--seconds", "2",
            "--capture", path.join(output, "cameras"), "--report", path.join(output, "camera-report.jsonl")], 80);
        if (rgbd) {
            await runWhileRecording(["scripts/diagnostics/inspect_cameras.py", "--sdk-path", "logs/camera_sdk",
                "--output", path.join(output, "rgbd"), "--probe-frames", "--rgb-size", "640", "480",
                "--save-rgbd-samples", "30"], 200);
        }
        await screenshot("studio-after.png");
    } finally {
        if (camera?.exitCode === null) camera.kill();
        socket?.close();
        browser.kill();
    }
}

const [output, flag] = process.argv.slice(2);
if (process.argv.length < 3 || process.argv.length > 4 || output.startsWith("--") || (flag !== undefined && flag !== "--rgbd")) {
    console.error("Usage: node scripts/diagnostics/capture_studio_pose.cjs <new output directory> [--rgbd]");
    process.exitCode = 2;
} else {
    capture(path.resolve(output), flag === "--rgbd").catch(error => { console.error(error.message); process.exitCode = 1; });
}
