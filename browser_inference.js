// In-browser BrainTumorCNN + Grad-CAM inference engine for static deployments (GitHub Pages / file://)
// Mirrors dataset.py preprocessing, model.py BrainTumorCNN architecture, and gradcam.py Grad-CAM overlays.

(function () {
    const DISPLAY_LABELS = {
        glioma: 'Glioma',
        meningioma: 'Meningioma',
        notumor: 'No Tumor',
        pituitary: 'Pituitary Tumor',
    };

    const LOCATION_HINTS = {
        glioma: 'Intraparenchymal Region (Grad-CAM focal activation)',
        meningioma: 'Extra-Axial / Dural Periphery (Grad-CAM focal activation)',
        pituitary: 'Sellar / Inferior Midline (Grad-CAM focal activation)',
    };

    let decodedWeights = null;

    function decodeF32Base64(b64) {
        const binary = atob(b64);
        const bytes = new Uint8Array(binary.length);
        for (let i = 0; i < binary.length; i++) {
            bytes[i] = binary.charCodeAt(i);
        }
        return new Float32Array(bytes.buffer);
    }

    function ensureDecodedWeights() {
        if (decodedWeights) return decodedWeights;
        const raw = window.NEUROSCAN_WEIGHTS;
        if (!raw) {
            throw new Error('Browser CNN weights (model_weights.js) are not loaded.');
        }
        decodedWeights = {
            imgSize: raw.img_size || 128,
            classNames: raw.class_names || ['glioma', 'meningioma', 'notumor', 'pituitary'],
            convs: raw.convs.map(layer => ({
                name: layer.name,
                outC: layer.out_channels,
                inC: layer.in_channels,
                k: layer.k,
                w: decodeF32Base64(layer.w_b64),
                b: decodeF32Base64(layer.b_b64),
            })),
            fc1: {
                inF: raw.fc1.in_features,
                outF: raw.fc1.out_features,
                w: decodeF32Base64(raw.fc1.w_b64),
                b: decodeF32Base64(raw.fc1.b_b64),
            },
            fc2: {
                inF: raw.fc2.in_features,
                outF: raw.fc2.out_features,
                w: decodeF32Base64(raw.fc2.w_b64),
                b: decodeF32Base64(raw.fc2.b_b64),
            },
        };
        return decodedWeights;
    }

    function conv2d3x3Pad1Relu(input, inC, h, w, weight, bias, outC) {
        const hw = h * w;
        const out = new Float32Array(outC * hw);
        for (let oc = 0; oc < outC; oc++) {
            const outOffset = oc * hw;
            const biasVal = bias[oc];
            const wOcBase = oc * inC * 9;

            // Initialize with bias
            for (let i = 0; i < hw; i++) {
                out[outOffset + i] = biasVal;
            }

            for (let ic = 0; ic < inC; ic++) {
                const inOffset = ic * hw;
                const wBase = wOcBase + ic * 9;
                const w00 = weight[wBase], w01 = weight[wBase + 1], w02 = weight[wBase + 2];
                const w10 = weight[wBase + 3], w11 = weight[wBase + 4], w12 = weight[wBase + 5];
                const w20 = weight[wBase + 6], w21 = weight[wBase + 7], w22 = weight[wBase + 8];

                for (let y = 0; y < h; y++) {
                    const rowOut = outOffset + y * w;
                    const yAbove = y > 0 ? inOffset + (y - 1) * w : -1;
                    const yMid = inOffset + y * w;
                    const yBelow = y < h - 1 ? inOffset + (y + 1) * w : -1;

                    for (let x = 0; x < w; x++) {
                        let acc = 0.0;
                        if (yAbove >= 0) {
                            if (x > 0) acc += input[yAbove + x - 1] * w00;
                            acc += input[yAbove + x] * w01;
                            if (x < w - 1) acc += input[yAbove + x + 1] * w02;
                        }
                        if (x > 0) acc += input[yMid + x - 1] * w10;
                        acc += input[yMid + x] * w11;
                        if (x < w - 1) acc += input[yMid + x + 1] * w12;
                        if (yBelow >= 0) {
                            if (x > 0) acc += input[yBelow + x - 1] * w20;
                            acc += input[yBelow + x] * w21;
                            if (x < w - 1) acc += input[yBelow + x + 1] * w22;
                        }
                        out[rowOut + x] += acc;
                    }
                }
            }

            // ReLU in-place
            for (let i = 0; i < hw; i++) {
                const v = out[outOffset + i];
                if (v < 0) out[outOffset + i] = 0;
            }
        }
        return out;
    }

    function maxPool2x2(input, channels, h, w) {
        const oh = h >> 1;
        const ow = w >> 1;
        const out = new Float32Array(channels * oh * ow);
        for (let c = 0; c < channels; c++) {
            const inBase = c * h * w;
            const outBase = c * oh * ow;
            for (let y = 0; y < oh; y++) {
                const r0 = inBase + (y * 2) * w;
                const r1 = inBase + (y * 2 + 1) * w;
                const oRow = outBase + y * ow;
                for (let x = 0; x < ow; x++) {
                    const x0 = x * 2;
                    let m = input[r0 + x0];
                    if (input[r0 + x0 + 1] > m) m = input[r0 + x0 + 1];
                    if (input[r1 + x0] > m) m = input[r1 + x0];
                    if (input[r1 + x0 + 1] > m) m = input[r1 + x0 + 1];
                    out[oRow + x] = m;
                }
            }
        }
        return out;
    }

    function adaptiveAvgPool3x3(input, channels, h, w) {
        const out = new Float32Array(channels * 9);
        const yRanges = [];
        const xRanges = [];
        for (let i = 0; i < 3; i++) {
            yRanges.push([Math.floor((i * h) / 3), Math.ceil(((i + 1) * h) / 3)]);
            xRanges.push([Math.floor((i * w) / 3), Math.ceil(((i + 1) * w) / 3)]);
        }
        for (let c = 0; c < channels; c++) {
            const inBase = c * h * w;
            const outBase = c * 9;
            for (let oy = 0; oy < 3; oy++) {
                const [sy, ey] = yRanges[oy];
                for (let ox = 0; ox < 3; ox++) {
                    const [sx, ex] = xRanges[ox];
                    let sum = 0.0;
                    const count = (ey - sy) * (ex - sx);
                    for (let iy = sy; iy < ey; iy++) {
                        const row = inBase + iy * w;
                        for (let ix = sx; ix < ex; ix++) {
                            sum += input[row + ix];
                        }
                    }
                    out[outBase + oy * 3 + ox] = sum / count;
                }
            }
        }
        return { pooled: out, yRanges, xRanges };
    }

    function linear(input, w, b, outF, inF, applyRelu) {
        const out = new Float32Array(outF);
        for (let o = 0; o < outF; o++) {
            let acc = b[o];
            const row = o * inF;
            for (let i = 0; i < inF; i++) {
                acc += input[i] * w[row + i];
            }
            out[o] = applyRelu && acc < 0 ? 0 : acc;
        }
        return out;
    }

    function softmax(logits) {
        let maxLogit = -Infinity;
        for (let i = 0; i < logits.length; i++) {
            if (logits[i] > maxLogit) maxLogit = logits[i];
        }
        const exps = new Float32Array(logits.length);
        let sumExp = 0.0;
        for (let i = 0; i < logits.length; i++) {
            const e = Math.exp(logits[i] - maxLogit);
            exps[i] = e;
            sumExp += e;
        }
        for (let i = 0; i < logits.length; i++) {
            exps[i] /= sumExp;
        }
        return exps;
    }

    function bilinearUpsampleAlignFalse(src, srcH, srcW, dstH, dstW) {
        const dst = new Float32Array(dstH * dstW);
        const scaleY = srcH / dstH;
        const scaleX = srcW / dstW;
        for (let dy = 0; dy < dstH; dy++) {
            let sy = (dy + 0.5) * scaleY - 0.5;
            if (sy < 0) sy = 0;
            if (sy > srcH - 1) sy = srcH - 1;
            const y0 = Math.floor(sy);
            const y1 = Math.min(y0 + 1, srcH - 1);
            const wy = sy - y0;

            for (let dx = 0; dx < dstW; dx++) {
                let sx = (dx + 0.5) * scaleX - 0.5;
                if (sx < 0) sx = 0;
                if (sx > srcW - 1) sx = srcW - 1;
                const x0 = Math.floor(sx);
                const x1 = Math.min(x0 + 1, srcW - 1);
                const wx = sx - x0;

                const v00 = src[y0 * srcW + x0];
                const v01 = src[y0 * srcW + x1];
                const v10 = src[y1 * srcW + x0];
                const v11 = src[y1 * srcW + x1];
                const top = v00 * (1 - wx) + v01 * wx;
                const bot = v10 * (1 - wx) + v11 * wx;
                dst[dy * dstW + dx] = top * (1 - wy) + bot * wy;
            }
        }
        return dst;
    }

    function jetColormapRGB(v) {
        // Matches matplotlib 'jet' colormap piecewise linear stops over [0, 1]
        const x = Math.max(0, Math.min(1, v));
        const r = Math.max(0, Math.min(1, 1.5 - Math.abs(4 * x - 3)));
        const g = Math.max(0, Math.min(1, 1.5 - Math.abs(4 * x - 2)));
        const b = Math.max(0, Math.min(1, 1.5 - Math.abs(4 * x - 1)));
        return [Math.round(r * 255), Math.round(g * 255), Math.round(b * 255)];
    }

    function buildGradcamOverlaysJS(heatmap, size = 256, threshold = 0.52) {
        const heatCanvas = document.createElement('canvas');
        heatCanvas.width = size;
        heatCanvas.height = size;
        const heatCtx = heatCanvas.getContext('2d');
        const heatImg = heatCtx.createImageData(size, size);

        const maskCanvas = document.createElement('canvas');
        maskCanvas.width = size;
        maskCanvas.height = size;
        const maskCtx = maskCanvas.getContext('2d');
        const maskImg = maskCtx.createImageData(size, size);

        const mask = new Uint8Array(size * size);
        let anyMask = false;
        let sumW = 0.0;
        let sumXW = 0.0;
        let sumYW = 0.0;
        let minX = size, maxX = -1, minY = size, maxY = -1;
        let activeCount = 0;

        for (let y = 0; y < size; y++) {
            for (let x = 0; x < size; x++) {
                const idx = y * size + x;
                const val = heatmap[idx];
                const px = idx * 4;

                const [r, g, b] = jetColormapRGB(val);
                const alpha = val < 0.18
                    ? 0
                    : Math.round(Math.max(0, Math.min(1, (val - 0.15) / 0.85)) * 205);
                heatImg.data[px] = r;
                heatImg.data[px + 1] = g;
                heatImg.data[px + 2] = b;
                heatImg.data[px + 3] = alpha;

                if (val >= threshold) {
                    mask[idx] = 1;
                    anyMask = true;
                    activeCount++;
                    sumW += val;
                    sumXW += x * val;
                    sumYW += y * val;
                    if (x < minX) minX = x;
                    if (x > maxX) maxX = x;
                    if (y < minY) minY = y;
                    if (y > maxY) maxY = y;
                }
            }
        }

        for (let y = 0; y < size; y++) {
            for (let x = 0; x < size; x++) {
                const idx = y * size + x;
                if (!mask[idx]) continue;
                const isEdge =
                    y === 0 || y === size - 1 || x === 0 || x === size - 1 ||
                    !mask[(y - 1) * size + x] || !mask[(y + 1) * size + x] ||
                    !mask[y * size + (x - 1)] || !mask[y * size + (x + 1)];
                const px = idx * 4;
                maskImg.data[px] = 0;
                maskImg.data[px + 1] = 242;
                maskImg.data[px + 2] = 254;
                maskImg.data[px + 3] = isEdge ? 240 : 115;
            }
        }

        heatCtx.putImageData(heatImg, 0, 0);
        maskCtx.putImageData(maskImg, 0, 0);

        let bbox = null;
        let coordX = 0.0;
        let coordY = 0.0;
        if (anyMask) {
            const cx = sumXW / sumW;
            const cy = sumYW / sumW;
            bbox = {
                x: Number(minX.toFixed(1)),
                y: Number(minY.toFixed(1)),
                w: Number(Math.max(8.0, maxX - minX + 1).toFixed(1)),
                h: Number(Math.max(8.0, maxY - minY + 1).toFixed(1)),
            };
            coordX = Number(((cx / size - 0.5) * 2.0).toFixed(2));
            coordY = Number(((0.5 - cy / size) * 2.0).toFixed(2));
        }

        return {
            gradcam_overlay_png: heatCanvas.toDataURL('image/png'),
            saliency_mask_png: maskCanvas.toDataURL('image/png'),
            bbox,
            centroid_norm: { x: coordX, y: coordY, z: 0.0 },
            active_area_pct: Number(((activeCount / (size * size)) * 100.0).toFixed(2)),
        };
    }

    function imageElementToTensor(img, imgSize) {
        const canvas = document.createElement('canvas');
        canvas.width = imgSize;
        canvas.height = imgSize;
        const ctx = canvas.getContext('2d');
        ctx.imageSmoothingEnabled = true;
        ctx.imageSmoothingQuality = 'high';
        ctx.drawImage(img, 0, 0, imgSize, imgSize);
        const { data } = ctx.getImageData(0, 0, imgSize, imgSize);

        const hw = imgSize * imgSize;
        const tensor = new Float32Array(3 * hw);
        for (let i = 0; i < hw; i++) {
            const px = i * 4;
            tensor[i] = data[px] / 127.5 - 1.0;
            tensor[hw + i] = data[px + 1] / 127.5 - 1.0;
            tensor[2 * hw + i] = data[px + 2] / 127.5 - 1.0;
        }
        return tensor;
    }

    function analyzeImageElement(img, filename = 'uploaded_mri.png') {
        const model = ensureDecodedWeights();
        const S = model.imgSize; // 128
        const input = imageElementToTensor(img, S);

        // Forward pass through BrainTumorCNN
        const c1 = maxPool2x2(
            conv2d3x3Pad1Relu(input, model.convs[0].inC, S, S, model.convs[0].w, model.convs[0].b, model.convs[0].outC),
            model.convs[0].outC, S, S
        ); // 64x64
        const c2 = maxPool2x2(
            conv2d3x3Pad1Relu(c1, model.convs[1].inC, S >> 1, S >> 1, model.convs[1].w, model.convs[1].b, model.convs[1].outC),
            model.convs[1].outC, S >> 1, S >> 1
        ); // 32x32
        const c3 = maxPool2x2(
            conv2d3x3Pad1Relu(c2, model.convs[2].inC, S >> 2, S >> 2, model.convs[2].w, model.convs[2].b, model.convs[2].outC),
            model.convs[2].outC, S >> 2, S >> 2
        ); // 16x16

        const featH = S >> 3; // 16
        const featW = S >> 3; // 16
        const conv4C = model.convs[3].outC; // 96
        const conv4Act = conv2d3x3Pad1Relu(
            c3, model.convs[3].inC, featH, featW, model.convs[3].w, model.convs[3].b, conv4C
        );

        const { pooled, yRanges, xRanges } = adaptiveAvgPool3x3(conv4Act, conv4C, featH, featW);
        const fc1Out = linear(pooled, model.fc1.w, model.fc1.b, model.fc1.outF, model.fc1.inF, true);
        const logits = linear(fc1Out, model.fc2.w, model.fc2.b, model.fc2.outF, model.fc2.inF, false);
        const probs = softmax(logits);

        let predIdx = 0;
        for (let i = 1; i < probs.length; i++) {
            if (probs[i] > probs[predIdx]) predIdx = i;
        }

        // Backward pass from logits[predIdx] to conv4Act for spatial Grad-CAM
        const dFc1 = new Float32Array(model.fc1.outF);
        const fc2Row = predIdx * model.fc2.inF;
        for (let j = 0; j < model.fc1.outF; j++) {
            dFc1[j] = fc1Out[j] > 0 ? model.fc2.w[fc2Row + j] : 0.0;
        }

        const dPool = new Float32Array(model.fc1.inF);
        for (let j = 0; j < model.fc1.outF; j++) {
            const g = dFc1[j];
            if (g === 0) continue;
            const row = j * model.fc1.inF;
            for (let k = 0; k < model.fc1.inF; k++) {
                dPool[k] += g * model.fc1.w[row + k];
            }
        }

        const featHW = featH * featW;
        const dConv4Act = new Float32Array(conv4C * featHW);
        for (let c = 0; c < conv4C; c++) {
            const gradBase = c * featHW;
            const poolBase = c * 9;
            for (let oy = 0; oy < 3; oy++) {
                const [sy, ey] = yRanges[oy];
                for (let ox = 0; ox < 3; ox++) {
                    const [sx, ex] = xRanges[ox];
                    const share = dPool[poolBase + oy * 3 + ox] / ((ey - sy) * (ex - sx));
                    for (let iy = sy; iy < ey; iy++) {
                        const row = gradBase + iy * featW;
                        for (let ix = sx; ix < ex; ix++) {
                            dConv4Act[row + ix] += share;
                        }
                    }
                }
            }
        }

        // Spatial Grad-CAM: ReLU(sum_c grad * act)
        const cam16 = new Float32Array(featHW);
        for (let p = 0; p < featHW; p++) {
            let sum = 0.0;
            for (let c = 0; c < conv4C; c++) {
                const idx = c * featHW + p;
                sum += dConv4Act[idx] * conv4Act[idx];
            }
            cam16[p] = sum > 0 ? sum : 0.0;
        }

        const cam256 = bilinearUpsampleAlignFalse(cam16, featH, featW, 256, 256);
        let camMin = Infinity;
        let camMax = -Infinity;
        for (let i = 0; i < cam256.length; i++) {
            if (cam256[i] < camMin) camMin = cam256[i];
            if (cam256[i] > camMax) camMax = cam256[i];
        }
        const span = camMax - camMin;
        if (span > 1e-8) {
            for (let i = 0; i < cam256.length; i++) {
                cam256[i] = (cam256[i] - camMin) / span;
            }
        } else {
            cam256.fill(0.0);
        }

        const overlays = buildGradcamOverlaysJS(cam256, 256, 0.52);
        const classKey = model.classNames[predIdx];
        const displayType = DISPLAY_LABELS[classKey] || classKey;
        const confidencePct = Number((probs[predIdx] * 100.0).toFixed(2));
        const isHealthy = classKey === 'notumor';

        const probabilities = {};
        for (let i = 0; i < model.classNames.length; i++) {
            const k = model.classNames[i];
            probabilities[DISPLAY_LABELS[k] || k] = Number((probs[i] * 100.0).toFixed(2));
        }

        let widthStr = '0.0 cm';
        let heightStr = '0.0 cm';
        let areaStr = '0.00 cm²';
        let volumeStr = '0.0 cm³';
        let location = 'N/A (No focal mass activation)';
        let bbox = null;
        let coords = { x: 0.0, y: 0.0, z: 0.0 };

        if (!isHealthy) {
            bbox = overlays.bbox;
            const mmPerPx = 240.0 / 256.0;
            const wCm = bbox ? Number(((bbox.w * mmPerPx) / 10.0).toFixed(2)) : 0.0;
            const hCm = bbox ? Number(((bbox.h * mmPerPx) / 10.0).toFixed(2)) : 0.0;
            const areaCm2 = Number(((wCm * hCm * Math.PI) / 4.0).toFixed(2));
            const volCm3 = Number((areaCm2 * Math.min(wCm, hCm) * 0.523).toFixed(2));
            widthStr = `${wCm.toFixed(1)} cm`;
            heightStr = `${hCm.toFixed(1)} cm`;
            areaStr = `${areaCm2.toFixed(2)} cm²`;
            volumeStr = `${volCm3.toFixed(1)} cm³`;
            coords = overlays.centroid_norm;
            location = LOCATION_HINTS[classKey] || 'Focal Grad-CAM Activation';
        }

        const probLines = model.classNames
            .map((k, i) => `${DISPLAY_LABELS[k] || k}: ${(probs[i] * 100).toFixed(1)}%`)
            .join(', ');

        const report =
            `Predicted Class: ${displayType} (${confidencePct.toFixed(1)}% softmax score)\n` +
            `Class Probabilities: ${probLines}\n` +
            `Grad-CAM Saliency Extent (240mm FOV approx): ${widthStr} x ${heightStr} ` +
            `(Area: ${areaStr}, Est. Ellipsoid Vol: ${volumeStr})\n` +
            `Localized Activation Region: ${location}\n\n` +
            `RESEARCH PROTOTYPE DISCLAIMER: Output is produced by the trained PyTorch BrainTumorCNN ` +
            `weights running directly in-browser with Grad-CAM attribution. It is NOT clinically validated ` +
            `and must NOT be used for medical diagnosis or treatment decisions.`;

        return {
            filename,
            class_key: classKey,
            type: displayType,
            confidence: confidencePct,
            probabilities,
            width: widthStr,
            height: heightStr,
            area: areaStr,
            volume: volumeStr,
            location,
            coordinates: coords,
            bbox,
            gradcam_overlay_png: isHealthy ? null : overlays.gradcam_overlay_png,
            saliency_mask_png: isHealthy ? null : overlays.saliency_mask_png,
            active_area_pct: overlays.active_area_pct,
            inference_mode: 'browser_cnn_weights',
            report,
        };
    }

    function analyzeDataUrl(dataUrl, filename = 'uploaded_mri.png') {
        return new Promise((resolve, reject) => {
            const img = new Image();
            img.onload = () => {
                try {
                    resolve(analyzeImageElement(img, filename));
                } catch (err) {
                    reject(err);
                }
            };
            img.onerror = () => reject(new Error('Could not decode uploaded image file.'));
            img.src = dataUrl;
        });
    }

    window.NeuroScanBrowserCNN = {
        isReady: () => Boolean(window.NEUROSCAN_WEIGHTS),
        analyzeImageElement,
        analyzeDataUrl,
    };
})();
