//! Networks on our own open firmware instead of Intel's: files `NAME.shvn`, compiled from ONNX by `shave-nn` in
//! festeraeb/myriad-fw, whose library `shave12` boots the stick with that firmware and runs them. They take pictures of any
//! size and answer with names, scores and boxes.
//!
//! The firmware is two files, `usbmon.mvcmd` and `leon.bin`, in one folder: `--own-firmware`, or `MOVIDIUS_OWN_FIRMWARE`, or
//! `/usr/local/share/movidius/own`. The word `model` instead of a folder runs everything in a model of the chip, without a
//! stick.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{anyhow, ensure, Context, Result};
use shave12::look::Eye;
use shave12::monitor::Link;
use shave12::shave_nn::image::Image;
use shave12::shave_nn::picture::Picture;
use shave12::usb::{self, Usb};
use shave12::{net, stick};
use tracing::info;

pub const FOLDER: &str = "/usr/local/share/movidius/own";
/// Ending of the network files.
pub const ENDING: &str = ".shvn";

/// Our firmware on the stick with one network in it. Dropped, it leaves the stick in its boot ROM.
pub struct Own {
    pub(crate) stick: stick::Stick,
    eye: Eye,
    key: u64,
}

impl Own {
    /// Reset and boot the stick, whatever it runs, and load the network. `key` tells it from others. What is loaded is kept
    /// until the files have been read: then `clear` is called.
    pub fn load(firmware: &str, network: &[u8], key: u64, clear: impl FnOnce()) -> Result<Self> {
        let t = Instant::now();
        let text = |e: String| anyhow!(e);
        let eye = Image::from_bytes(network).and_then(Eye::new).map_err(text)?;
        let mut stick = if firmware == "model" {
            clear();
            stick::Stick::open("model", "-", |t| info!("{}", t.trim()))
        } else {
            let file = |name: &str| Path::new(firmware).join(name);
            let read = |name: &str| std::fs::read(file(name)).with_context(|| format!("our firmware: {}", file(name).display()));
            let (monitor, leon) = (read("usbmon.mvcmd")?, read("leon.bin")?);
            clear();
            stick::Stick::boot(&monitor, &leon, |t| info!("{}", t.trim()))
        }
        .map_err(text)?;
        net::start(&mut stick.m, &eye.image, true).map_err(text)?;
        info!("own firmware with a network of {} bytes after {:.2?}", network.len(), t.elapsed());
        Ok(Self { stick, eye, key })
    }

    pub fn has(&self, key: u64) -> bool {
        self.key == key
    }

    /// One picture: the list of what was found, as JSON, and the milliseconds from sending it to the answer (in the model:
    /// what its cycles are at 600 MHz).
    pub fn see(&mut self, p: &Picture) -> Result<(String, f64)> {
        let (found, ms) = self.eye.see(&mut self.stick.m, p).map_err(|e| anyhow!(e))?;
        self.stick.faults().map_err(|e| anyhow!(e))?;
        Ok((self.eye.list(&found), ms))
    }

    /// True when no stick is used: nothing it says was measured.
    pub fn model(&self) -> bool {
        self.stick.m.link.model()
    }

    /// Keeps the stick from resetting itself, and tells whether it still answers.
    pub fn awake(&mut self) -> bool {
        self.stick.echo().is_ok()
    }
}

/// The stick that a killed program left with our firmware in it, claimed. None when there is none, or a program works with it.
fn left_behind<D>(find: impl Fn() -> Option<PathBuf>, claim: impl Fn(&PathBuf) -> std::result::Result<D, String>, pause: Duration) -> Option<D> {
    find()?;
    // a program that has just booted the stick claims it within two seconds
    std::thread::sleep(pause);
    claim(&find()?).ok()
}

/// Puts a stick that was left with our firmware back into its boot ROM. By itself it does that only when nobody asks it
/// anything for a while, and this service looks at every stick each few seconds. False when it does not come back.
pub fn reset_left_behind() -> bool {
    let Some(stick) = left_behind(|| usb::find(usb::OURS).pop(), Usb::open, Duration::from_secs(3)) else { return true };
    info!("the stick was left with our own firmware, asking it to reset");
    let _ = stick.send(b"R");
    drop(stick);
    usb::wait_for(usb::ROM, Duration::from_secs(5)).is_ok()
}

/// The bytes of a picture file (jpeg, png, PPM), turned upright when the file says how.
pub fn decode(bytes: &[u8]) -> Result<Picture> {
    use image::ImageDecoder;
    if bytes.starts_with(b"P6") {
        return Picture::read(&mut &*bytes).map_err(|e| anyhow!(e))?.context("an empty picture");
    }
    let mut d = image::ImageReader::new(std::io::Cursor::new(bytes)).with_guessed_format()?.into_decoder().context("decode image")?;
    // the size in the head is only a claim: over the usual limit of the decoder (512 MB unpacked) no room is made for it
    let (w, h) = d.dimensions();
    image::Limits::default().reserve(d.total_bytes()).map_err(|_| anyhow!("a picture of {w} x {h} pixels is too large"))?;
    let turn = d.orientation()?;
    let mut i = image::DynamicImage::from_decoder(d).context("decode image")?;
    i.apply_orientation(turn);
    ensure!(i.width() > 0 && i.height() > 0, "an empty picture");
    let i = i.to_rgb8();
    Ok(Picture { w: i.width() as usize, h: i.height() as usize, rgb: i.into_raw() })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 57 bytes that claim 12 TB: the size in the head is checked before room is made for it.
    #[test]
    fn a_small_file_that_claims_a_huge_picture_is_refused() {
        let file = b"\x89PNG\r\n\x1a\n\0\0\0\x0dIHDR\0\x1e\x84\x80\0\x1e\x84\x80\x08\x02\0\0\0\x7b\x25\x63\x9b\0\0\0\0IDAT\x35\xaf\x06\x1e\0\0\0\0IEND\xae\x42\x60\x82";
        assert!(decode(file).is_err_and(|e| format!("{e:#}").contains("too large")));
    }

    #[test]
    fn only_a_stick_that_nobody_holds_was_left_behind() {
        let (there, none) = (|| Some(PathBuf::from("stick")), || None);
        let claimed = |p: &PathBuf| Ok(p.clone());
        assert_eq!(left_behind(there, claimed, Duration::ZERO), there());
        // a program works with it
        assert_eq!(left_behind(there, |_| Err::<PathBuf, _>("Device or resource busy".into()), Duration::ZERO), None);
        // a boot ROM or Intel's firmware: nothing to wait for
        assert_eq!(left_behind(none, claimed, Duration::from_secs(3600)), None);
    }

    #[test]
    fn a_png_becomes_a_picture() {
        let mut i = image::RgbImage::new(3, 2);
        i.put_pixel(2, 1, image::Rgb([7, 8, 9]));
        let mut b = std::io::Cursor::new(vec![]);
        i.write_to(&mut b, image::ImageFormat::Png).unwrap();
        let p = decode(b.get_ref()).unwrap();
        assert_eq!((p.w, p.h, &p.rgb[15..]), (3, 2, &[7u8, 8, 9][..]));
        assert!(decode(b"not a picture").is_err());
        // the third kind of picture the guide names
        let p = decode(b"P6 1 2 255\nabcdef").unwrap();
        assert_eq!((p.w, p.h, &p.rgb[..]), (1, 2, &b"abcdef"[..]));
        assert!(decode(b"P6 1 2 255\nabc").is_err());
    }
}
