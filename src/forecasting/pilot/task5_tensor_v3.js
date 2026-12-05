(() => {
    const container = document.getElementById("lab4-tensor-wave-v3");
    const plot = container.querySelector(".plot");
    const quantity = container.querySelector(".quantity");
    const scope = container.querySelector(".scope");
    const slider = container.querySelector(".step");
    const counter = container.querySelector(".counter");
    const play = container.querySelector(".play");
    const pause = container.querySelector(".pause");
    const zoomIn = container.querySelector(".zoom-in");
    const zoomOut = container.querySelector(".zoom-out");
    const resetView = container.querySelector(".reset-view");
    const controls = [quantity, scope, slider, play, pause, zoomIn, zoomOut, resetView];
    const bytes = Uint8Array.from(atob("__LAB4_EDGE_DATA__"), c => c.charCodeAt(0));
    const edge = new Float32Array(bytes.buffer);
    const stride = 44 * 44 * 8;
    let changeLimit = 0;
    for (let i = stride; i < edge.length; i++) {
        changeLimit = Math.max(changeLimit, Math.abs(edge[i] - edge[i - stride]));
    }

    function plane(slots, port) {
        const x = [], y = [], z = [], i = [], j = [], k = [];
        const width = slots + 1;
        for (let source = 0; source <= slots; source++) {
            for (let consumer = 0; consumer <= slots; consumer++) {
                x.push(source - 0.5);
                y.push(consumer - 0.5);
                z.push(port + 1);
                if (source < slots && consumer < slots) {
                    const a = source * width + consumer;
                    i.push(a, a);
                    j.push(a + width, a + width + 1);
                    k.push(a + width + 1, a + 1);
                }
            }
        }
        return {x, y, z, i, j, k};
    }

    function values(step, slots, port, differences) {
        const faces = [];
        for (let source = 0; source < slots; source++) {
            for (let consumer = 0; consumer < slots; consumer++) {
                const at = (step - 1) * stride + (source * 44 + consumer) * 8 + port;
                const value = differences ? edge[at] - edge[at - stride] : edge[at];
                faces.push(value, value);
            }
        }
        return faces;
    }

    function guides(slots, ports) {
        const grid = {x: [], y: [], z: []};
        const vertical = {x: [], y: [], z: []};
        const last = slots - 0.5;
        for (let port = 1; port <= ports; port++) {
            for (let i = 0; i <= slots; i++) {
                const at = i - 0.5;
                grid.x.push(at, at, null, -0.5, last, null);
                grid.y.push(-0.5, last, null, at, at, null);
                grid.z.push(port + 0.001, port + 0.001, null, port + 0.001, port + 0.001, null);
            }
        }
        for (const x of [-0.5, last]) {
            for (const y of [-0.5, last]) {
                vertical.x.push(x, x, null);
                vertical.y.push(y, y, null);
                vertical.z.push(1, ports, null);
            }
        }
        const style = {type: "scatter3d", mode: "lines", hoverinfo: "skip", showlegend: false};
        return [
            {...style, ...grid, line: {color: "rgba(190,207,225,.18)", width: 1}},
            {...style, ...vertical, line: {color: "rgba(77,96,118,.42)", width: 1, dash: "dash"}},
        ];
    }

    const frameOptions = {mode: "immediate", frame: {duration: 0, redraw: true}, transition: {duration: 0}};
    const frameName = step => "step-" + step;
    let displayedScope;
    let zoomScale = 1;
    function defaultCamera(full) {
        const distance = 1.04;
        return {
            projection: {type: "orthographic"},
            eye: {x: 1.55 * distance, y: 1.9 * distance, z: (full ? 0.92 : 1.45) * distance},
        };
    }
    function setStep(step) {
        slider.value = step;
        counter.textContent = quantity.value === "change"
            ? "Step " + step + " / 8  (minus step " + (step - 1) + ")"
            : "Step " + step + " / 8";
    }

    async function rebuild() {
        for (const control of controls) control.disabled = true;
        const differences = quantity.value === "change";
        const full = scope.value === "full";
        const slots = full ? 44 : 11;
        const ports = full ? 8 : 3;
        const first = differences ? 2 : 1;
        const step = Math.max(first, Number(slider.value));
        const camera = displayedScope === scope.value && plot.layout?.scene?.camera
            ? plot.layout.scene.camera : defaultCamera(full);
        if (displayedScope !== scope.value) zoomScale = 1;
        displayedScope = scope.value;
        slider.min = first;
        setStep(step);
        const data = [];
        for (let port = 0; port < ports; port++) {
            data.push({
                type: "mesh3d", ...plane(slots, port),
                intensity: values(step, slots, port, differences),
                intensitymode: "cell", flatshading: true, hoverinfo: "skip",
                lighting: {ambient: 1, diffuse: 0, specular: 0, fresnel: 0},
                colorscale: differences
                    ? [[0, "#3055a3"], [0.5, "#edece9"], [1, "#ae3b36"]]
                    : "Viridis",
                cauto: false, cmin: differences ? -changeLimit : 0,
                cmax: differences ? changeLimit : 1, showscale: port === 0,
                colorbar: {
                    title: {text: differences ? "Signed change" : "Probability"},
                    thickness: 15, len: 0.65, tickformat: ".2f",
                },
            });
        }
        data.push(...guides(slots, ports));
        const axis = title => ({
            title: {text: title}, showbackground: false, zeroline: false,
            gridcolor: "#e0e6ed", tickfont: {size: 11},
        });
        const slotAxis = title => ({
            ...axis(title), range: [-0.5, slots - 0.5],
            tickvals: full ? [0, 10, 20, 30, 43] : [0, 2, 4, 6, 8, 10],
        });
        Plotly.purge(plot);
        plot.style.height = full ? "690px" : "610px";
        await Plotly.newPlot(plot, data, {
            margin: {l: 0, r: 12, t: 12, b: 0},
            paper_bgcolor: "#fff", font: {color: "#17283e"},
            uirevision: "lab4-wave-camera",
            scene: {
                camera, dragmode: "orbit", aspectmode: "manual",
                aspectratio: {x: 1, y: 1, z: full ? 1.65 : 1.05},
                xaxis: slotAxis("Source slot i"), yaxis: slotAxis("Consumer slot j"),
                zaxis: {...axis("Operand position r"), range: [0.8, ports + 0.2],
                        tickvals: Array.from({length: ports}, (_, i) => i + 1)},
            },
        }, {responsive: true, scrollZoom: true, displaylogo: false});
        const traces = Array.from({length: ports}, (_, port) => port);
        const frames = [];
        for (let i = first; i <= 8; i++) {
            frames.push({
                name: frameName(i), traces,
                data: traces.map(port => ({type: "mesh3d", intensity: values(i, slots, port, differences)})),
            });
        }
        await Plotly.addFrames(plot, frames);
        plot.on("plotly_animatingframe", event => setStep(Number(event.name.split("-")[1])));
        plot.on("plotly_afterplot", applyZoom);
        applyZoom();
        for (const control of controls) control.disabled = false;
    }

    // Mode changes replace the frame sequence. Camera changes remain local to the plot.
    for (const menu of [quantity, scope]) menu.addEventListener("change", rebuild);
    slider.addEventListener("input", () => {
        const step = Number(slider.value);
        setStep(step);
        Plotly.animate(plot, [frameName(step)], frameOptions).catch(() => {});
    });
    play.addEventListener("click", () => {
        const step = Number(slider.value);
        const start = step === 8 ? Number(slider.min) : step;
        const names = Array.from({length: 9 - start}, (_, i) => frameName(start + i));
        Plotly.animate(plot, names, {...frameOptions, frame: {duration: 800, redraw: true}}).catch(() => {});
    });
    pause.addEventListener("click", () => Plotly.animate(plot, [null], frameOptions).catch(() => {}));
    function applyZoom() {
        // Scale the WebGL scene independently of the fixed probability color bar.
        const scene = plot.querySelector(".gl-container");
        if (scene) scene.style.transform = "scale(" + zoomScale + ")";
    }
    function zoom(multiplier) {
        zoomScale = Math.max(0.55, Math.min(2, zoomScale * multiplier));
        applyZoom();
    }
    zoomIn.addEventListener("click", () => zoom(1.15));
    zoomOut.addEventListener("click", () => zoom(1 / 1.15));
    resetView.addEventListener("click", () => {
        zoomScale = 1;
        applyZoom();
        Plotly.relayout(plot, {"scene.camera": defaultCamera(scope.value === "full")});
    });
    rebuild().catch(error => { counter.textContent = "Viewer error: " + error.message; });
})();
