# RuView (my fork)

This is my fork of [ruvnet/RuView](https://github.com/ruvnet/RuView), an open-source (MIT) Wi-Fi sensing platform. It uses channel state information (CSI) from low-cost ESP32 boards to detect presence, movement and breathing without cameras.

## What I did with it

- Built a six-node ESP32-S3 Wi-Fi CSI mesh across my one-bedroom apartment, running upstream's node firmware. There was one node each in the living room, kitchen, dining area, entry and hallway, and one by the couch.
- Added an HLK-LD2410 24 GHz mmWave radar to the couch node for presence and distance alongside the CSI data, using upstream's radar driver.
- Connected a Raspberry Pi Zero 2 W camera to upstream's pose-fusion page as an HLS (HTTP Live Streaming) video source. That meant attaching hls.js to the video element before loading the stream, and setting `crossOrigin` before the source so the page could read frames.
- Kept upstream's Rust sensing server running on a Windows PC. I added start, stop and status scripts, a loop that restarts it five seconds after a crash, and an automatic start at logon.
- Built a live top-down heatmap with room labels. The server's signal field stopped showing movement whenever the couch node sent its vital-sign frames. So the heatmap computed its own activity score for each node, from the variance of its signal strength (RSSI) and CSI amplitude. It drew each score at that node's position.

## Custom sensor board

I also designed a palm-sized sensor board (the "puck"), one per room, to replace the off-the-shelf parts.

- One board design, two builds. Core is built around an ESP32-S3 module for Wi-Fi CSI, with a cable to an HLK-LD2460 mmWave radar. Anchor adds a DWM3000 ultra-wideband (UWB) radio and a microphone. The board also has a Qwiic port for add-on sensors.
- Designed in KiCad and Altium: 4 layers, 54 x 55 mm.
- Rev B targets whole-room coverage from one puck mounted high in a room corner. It also fixes problems found in a review of Rev A. For example, a linear regulator that would have overheated is now a buck converter, and an undersized 0.5 A polyfuse is now 1.1 A.
- Rev B is fully routed, and KiCad's design rule check (DRC) found no unconnected items and no copper violations. Its fabrication files (Gerbers, drill, BOM, pick-and-place) are ready. It has not been ordered or built.

## Privacy

- The board has no camera. The Pi camera above was only part of the apartment prototype.
- Only the Anchor build has a microphone. It is meant for shared areas, and a hardware switch cuts its power.
- Raw sensor data is meant to stay on local hardware. Only counts and alerts would leave the home.
- The project is meant only for consent-based uses, such as aging in place.

## Status

The apartment setup ended with my move in September 2026.

Next steps:

- Order a small trial batch of boards (four Core, two Anchor).
- Rebase my changes onto current upstream.
- Test self-supervised pretraining, so a new home needs little or no manual labeling.

My deployment code (the heatmap, the HLS camera input and the server scripts) is in a local copy, not in this fork. The board design files are not public either. Apart from one housekeeping commit, this fork is a June 2026 snapshot of upstream. Use upstream for current code.

For RuView itself (features, setup, firmware), see the [upstream README](https://github.com/ruvnet/RuView#readme).
