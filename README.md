# movidius-rust

Pure-Rust host for the Intel Movidius Neural Compute Stick 1 (Myriad 2, MA2450): boot the stick over USB,
load a compiled network (or one built here, stage by stage), run tensors, read results, or offer all of it as a network service. Usable as a library (`movidius_rust::{device, v1, graph, glint}`) and as a command-line program. No OpenVINO, no Intel NCSDK host library.

It works with two kinds of firmware:

| Firmware | Networks | What you need |
|---|---|---|
| Our own, open: [myriad-fw](https://github.com/festeraeb/myriad-fw) (since 0.4.0) | `NAME.shvn`, made from ONNX files by the compiler there; weights of 8, 4, 2 or 1 bits | nothing from Intel. `usbmon.mvcmd` and `leon.bin` are in the release |
| Intel's, closed | `NAME.graph` from Intel's NCSDK v1 compiler; products and convolutions built here | Intel's firmware file, see below |

The service changes from one to the other by itself. If you like the language Blood better: `blood/host` in myriad-fw has the same
service for our own firmware, with the same requests and answers.

See `docs/USING_THE_STICK.md` for the full guide, `NOTICE` for attribution (Apache-2.0 protocol sources).

## Build and use

```bash
cargo build --release
movidius-rust status                       # list sticks
movidius-rust boot                         # upload firmware (03e7:2150 -> 03e7:f63b)
movidius-rust ping -c 20                   # real v1 status reads, each reply validated
movidius-rust run -g net.graph -i img.jpg -l synset_words.txt -r 10
movidius-rust daemon --peers OTHER:8185    # network service on :8185 (docs/SERVICE.md), boots a fresh stick
movidius-rust daemon --home NAME           # the same, and the stick stays on our own firmware with NAME.shvn loaded
movidius-rust run -g net.graph -i img.jpg -r 100 --pipeline   # serial vs two-in-flight throughput
```

The daemon is a streaming network service: inputs go in and results come out on one connection, and a daemon without a stick
passes the work to a peer that has one. See `docs/SERVICE.md`.

## Use it from a program

```rust
let mut stick = movidius_rust::stick::Stick::open()?;             // finds the firmware and a stick
let y = stick.matmul(m, k, n, &x, &weights, Some(&bias), false)?;  // y = x * weights + bias
let z = stick.conv2d(h, w, c_in, c_out, 3, &image, &kernel, None)?;
```

`Stick` boots the stick, keeps the last graph loaded, and resets the stick before another graph goes on and when it is
dropped. `movidius-rust check` runs products and convolutions through it and compares each with the CPU.

## Access (Linux)

Without a rule only root may open the stick, and a boot fails with "Access denied":

```bash
sudo install -m644 packaging/99-movidius.rules /etc/udev/rules.d/
sudo udevadm control --reload && sudo udevadm trigger --attr-match=idVendor=03e7 --action=add
```

The user must be in group `video`, or be logged in at the machine.

## Our own firmware

Put `usbmon.mvcmd` and `leon.bin` into `/usr/local/share/movidius/own` (or name the folder with `--own-firmware`), and the `.shvn` files into
the graph folder. How to make one from an ONNX file: [docs/NETWORKS.md](https://github.com/festeraeb/myriad-fw/blob/main/docs/NETWORKS.md) of myriad-fw.

## Intel's firmware (not included; only for `.graph` files, `/v1/matmul` and `/v1/conv2d`)

Looked for in: `--firmware FILE`, `MOVIDIUS_FIRMWARE`, `firmware/`, beside the program, `~/.local/share/movidius`,
`/usr/local/share/movidius`, `/usr/share/movidius`.

Use the firmware that matches the v1 protocol and the graph compiler:

* Source: `https://downloadmirror.intel.com/28192/eng/NCSDK-1.12.01.01.tar.gz` (from `get_mvcmd.sh` in
  https://github.com/movidius/ncsdk). Intel's mirror now answers 403; the Internet Archive snapshot
  `http://web.archive.org/web/20191119142208id_/<same URL>` works (tarball sha256
  `df5261ab79697f3c564279010aebbc8fd171f57290a84f636201aee82368a3b2`).
* File inside: `NCSDK-1.12.01.01/ncsdk-x86_64/fw/MvNCAPI.mvcmd`, md5 `0f0eb9f1a529f2ef55c09d9fae72eb95`,
  save as `firmware/MvNCAPI-ma2450.mvcmd`. `tools/ncs1-compile/fetch.sh` does the download and checks.
* A different build, md5 `0ccf0926db369c23647a98b6468e9331` (1051388 bytes), boots to `03e7:f63b` but then
  drops off the bus and does not answer v1 traffic; do not use it.

## Measured (Intel NCS1 on a Linux x86-64 host, 2026-10-28/29)

| What | Result |
|---|---|
| SqueezeNet v1.1 on a real image | top-5 identical to Caffe fp32 on the CPU; largest output difference 0.0032 |
| Time per inference | about 33.9 ms, set by the stick: the firmware's own layer timings add up to 29.2 ms; USB and host take about 0.4 ms |
| Two inferences in flight | +1.4% throughput (29.1 to 29.5 per second), so host-side tuning is not worth chasing |
| Hand-built K x K convolution (glint pass), K = 3 to 11, 64 x 64 x 4 tile (2026-12-13) | matches the CPU FP16 reference: largest difference 0.04 to 0.21 on values up to about 35; 1.4 to 6.6 ms of device time a tile. Channel counts must be multiples of 8 (see docs) |

With our own firmware (2026-12-31, through the service): SqueezeNet 1.1 takes 23 ms per picture; a small clothes network with 1-bit weights 1.6 ms.

**One rule with Intel's firmware:** reset the stick after any graph has run and before loading another, or it can drop off the USB bus
until it is unplugged. The tool does this for you; see `docs/USING_THE_STICK.md`.

## With Lemonade

`movidius-rust serve` speaks enough of the OpenAI-style API for Lemonade to list it: `GET /v1/models` shows the
loaded vision graph (`"generates_text": false`), and real inference is `POST /v1/infer`. Chat and text completions
answer HTTP 501, because the NCS1 runs compiled vision graphs, not language models. It ships as part of
"Bitter Lemons" in the NautiK9 Lemonade Stand.

## Licence

Apache License 2.0 (`LICENSE`). The NCSDK v1 protocol work is credited in `NOTICE`. Intel's device firmware is
not included and is not covered by this licence; download it yourself as described above.
