/*
 * @Author: yu-jinh yjh849625800@gmail.com
 * @Date: 2025-02-13 13:47:16
 * @LastEditors: yu-jinh yjh849625800@gmail.com
 * @LastEditTime: 2025-02-14 11:57:51
 * @FilePath: \code\policy_learning_pipline\bos_learning\data_collection_dora\node\teleop\streaming\client_depth.js
 * @Description: 
 * 
 */
var pc = null;

function start() {
    var config = {
        sdpSemantics: 'unified-plan'
    };

    pc = new RTCPeerConnection(config);

    // 监听 WebRTC 视频轨道
    let counter = 0
    pc.addEventListener('track', (evt) => {
        // console.log(evt.track);
        if (evt.track.kind === 'video') {
            if (counter == 0) {
                console.log("video1");
                document.getElementById('video').srcObject = new MediaStream([evt.track]);
            }
            else {
                console.log("depth1");
                document.getElementById('depthCanvas').srcObject = new MediaStream([evt.track]);
            }
            counter += 1;
        }
        else {
            document.getElementById('audio').srcObject = new MediaStream([evt.track]);
        }
    });

    negotiate();

    document.getElementById('start').style.display = 'none';
    document.getElementById('stop').style.display = 'inline-block';

    // 监控连接状态
    pc.onconnectionstatechange = () => console.log('Connection state:', pc.connectionState);
    pc.oniceconnectionstatechange = () => console.log('ICE connection state:', pc.iceConnectionState);
}

function stop() {
    document.getElementById('stop').style.display = 'none';

    // 关闭 WebRTC 连接
    if (pc) {
        setTimeout(() => {
            pc.close();
            pc = null;
        }, 500);
    }
}

function negotiate() {
    pc.addTransceiver('video', { direction: 'recvonly' });
    pc.addTransceiver('video', { direction: 'recvonly' });
    pc.addTransceiver('audio', { direction: 'recvonly' });

    return pc.createOffer().then((offer) => {
        return pc.setLocalDescription(offer);
    }).then(() => {
        return new Promise((resolve) => {
            if (pc.iceGatheringState === 'complete') {
                resolve();
            } else {
                pc.addEventListener('icegatheringstatechange', () => {
                    if (pc.iceGatheringState === 'complete') {
                        resolve();
                    }
                });
            }
        });
    }).then(() => {
        var offer = pc.localDescription;
        return fetch('/offer', {
            body: JSON.stringify({
                sdp: offer.sdp,
                type: offer.type
            }),
            headers: { 'Content-Type': 'application/json' },
            method: 'POST'
        });
    }).then(response => response.json()).then(answer => {
        return pc.setRemoteDescription(answer);
    }).catch((e) => {
        alert(e);
    });
}

// 处理 RGBA 视频帧
function processVideoFrame() {
    const videoElement = document.getElementById('video');
    const depthCanvas = document.getElementById('depthCanvas');
    const depthCtx = depthCanvas.getContext('2d');

    if (videoElement.paused || videoElement.ended) {
        return;
    }

    const width = videoElement.videoWidth;
    const height = videoElement.videoHeight;

    depthCanvas.width = width;
    depthCanvas.height = height;

    const offscreenCanvas = document.createElement('canvas');
    const offscreenCtx = offscreenCanvas.getContext('2d');
    offscreenCanvas.width = width;
    offscreenCanvas.height = height;

    function renderFrame() {
        if (videoElement.paused || videoElement.ended) {
            return;
        }

        // 绘制视频帧到 Offscreen Canvas
        offscreenCtx.drawImage(videoElement, 0, 0, width, height);
        let imageData = offscreenCtx.getImageData(0, 0, width, height);
        let pixels = imageData.data; // 获取 RGBA 数据

        // 创建 深度信息 ImageData
        let depthData = depthCtx.createImageData(width, height);

        // 提取 Alpha 通道（深度信息）
        for (let i = 0; i < pixels.length; i += 4) {
            let alpha = pixels[i + 3]; // Alpha 通道存储的是深度数据
            depthData.data[i] = alpha;
            depthData.data[i + 1] = alpha;
            depthData.data[i + 2] = alpha;
            depthData.data[i + 3] = 255; // 设为完全不透明
        }

        // 绘制深度信息到 depthCanvas
        depthCtx.putImageData(depthData, 0, 0);

        requestAnimationFrame(renderFrame);
    }

    requestAnimationFrame(renderFrame);
}
