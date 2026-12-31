# The stick as a streaming network service

`movidius-rust daemon` listens on port 8185. One request says what to run; its body carries input after input, and each result comes
back on the same connection as soon as the stick has it. A single call is a stream of one.

The stick can be in any machine. Run the daemon on every machine that programs ask, with `--peers host:8185,...`. A daemon without a stick
passes the connection to the peer that has one. Move the stick, and nothing changes for the programs. `/health` names the node it is in.

| Request | Body | Query |
|---|---|---|
| `POST /v1/matmul` | weights `[k][n]`, bias `[n]` if `bias=1`, then inputs `[m][k]` | `m k n`, `bias=1`, `relu=1` |
| `POST /v1/conv2d` | weights `[k][k][cin][cout]`, bias `[cout]` if `bias=1`, then inputs `[h][w][cin]` | `h w cin cout k`, `bias=1` |
| `POST /v1/stream` | inputs for a compiled graph, f32 | `graph=NAME`, or `graph_bytes=N` with the graph first in the body; `format=f32\|f16\|image`, `top=K`, `output=1`, image options as for `serve` |
| `POST /v1/infer` | one whole input, such as a JPEG | as `/v1/stream`; `format` follows the Content-Type |
| `POST /v1/infer`, `/v1/stream` for a network on our own firmware | a picture file; or pictures, each with its length in front (u32), or PPM files one after the other | `graph=NAME`, `format=image\|ppm` |
| `GET /v1/models` | | the graphs in `--graphs` |
| `GET /health`, `/status`, `/v1/status`; `/ping?count=N`; `POST /boot` | | |

- Numbers are little-endian f32 unless `format=f16`. With `format=image` each image has its length in front (u32).
- Results are lines of JSON. With `out=f32` each is a 24-byte head and then f32 values: u32 code (0 result, 1 error text), u32 payload
  bytes, f32 stick ms, f32 call ms, f32 degrees C, u32 1 when a graph had to be loaded.
- The body may be chunked (a live source) or have a Content-Length.
- A stream holds the stick until it ends. Another one waits up to 30 s (`wait=SECONDS`) and then gets 503.
- Read results while sending. A stream that is silent for 30 s, or whose results nobody takes, is closed.
- Different weights mean a reset and reload, about 2 s. The last graph stays loaded between streams.
- There is no sign-in: anyone who can reach the port can use the stick. Keep it on a trusted network.

```bash
curl --data-binary @dog.jpg -H 'content-type: image/jpeg' 'http://NODE:8185/v1/infer?graph=squeezenet11&top=3'
```

```rust
let stick = movidius_rust::remote::Remote::open("NODE:8185")?;
stick.matmul_stream(m, k, n, &weights, None, false)?.each(inputs, |i, y, info| { /* result i */ })?;
```

## Networks on our own firmware

Files that end in `.shvn` in the graph folder run on the open firmware of [myriad-fw](https://github.com/festeraeb/myriad-fw) instead of
Intel's. Its compiler makes them from ONNX networks. They take pictures of any size (jpeg, png or PPM) and answer with names, or with
names and boxes in pixels of the picture:

```
{"input":0,"call_ms":21.402,"loaded_graph":false,"found":[{"name":"deer","score":0.912,"box":[410,220,655,480]}]}
```

Going from one firmware to the other resets and boots the stick by itself, a few seconds. `/v1/models` says which firmware a network needs.
The firmware (`usbmon.mvcmd` and `leon.bin` from `out/top` of myriad-fw, built with `ABS_POLLS=0`) lies in `/usr/local/share/movidius/own`,
or where `--own-firmware` says. `--own-firmware model` runs these networks in a model of the chip, for tests without a stick; the answers
then say `"model":true`, and their times are not measurements.

`--home NAME` puts `NAME.shvn` on the stick whenever nobody wants something else. The stick then starts with our firmware, and a minute
after work that needed Intel's (`.graph` files, `/v1/matmul`, `/v1/conv2d`) it goes back. Of two networks with one name ours is taken;
`graph=NAME.graph` asks for Intel's. Networks with their weights in the stick's 512 MB (option `ddr`) need the firmware of `out/far`.

A film from a camera, one line of answer for each picture:

```bash
ffmpeg -i CAMERA -vf fps=5 -f image2pipe -c:v ppm - | curl -sN -T - 'http://NODE:8185/v1/stream?graph=camera&format=ppm'
```

## Install

`packaging/movidius-daemon.service` (edit `--peers`), the program in `/usr/local/bin`, firmware in `/usr/local/share/movidius`, graphs in
`/usr/local/share/movidius/graphs`. Test from any machine: `movidius-rust check --url NODE:8185`.

## Measured (2026-12-14, stick in one server, asked through another over the local network)

| What | Result |
|---|---|
| 16 products and convolutions against the CPU | all agree |
| 100 inputs through one 64 x 128 x 64 product | first result after 1.9 s (graph load), then 3.5 ms each |
| SqueezeNet, 5 images in one stream | 34.5 ms each on the stick side |
