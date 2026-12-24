//! Pictures and textures a person names, read from their files: PNG, JPEG, BMP, TGA, WebP, GIF, TIFF, DDS, OpenEXR and
//! Radiance HDR. What a file is, its content says (models name BMPs `.spa` and PNGs `.bmp`); its name is asked only where the
//! content does not tell (a TGA has no mark of its own).

use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use anyhow::{Context, Result, ensure};
use image::codecs::png::{CompressionType, FilterType, PngEncoder};
use image::{DynamicImage, ExtendedColorType, ImageDecoder, ImageEncoder, ImageFormat, ImageReader, RgbaImage};
use std::borrow::Cow;

/// What a picture's header says.
#[derive(Clone, Copy, Debug)]
pub struct Head {
    pub format: ImageFormat,
    pub size: [u32; 2],
    pub alpha: bool,
    /// Its values are light, not steps of a screen (OpenEXR, HDR).
    pub float: bool,
}

/// The picture in a file.
pub fn open(path: impl AsRef<Path>) -> Result<DynamicImage> {
    let path = path.as_ref();
    let said = || path.display().to_string();
    if let Some((plain, mut file)) = Plain::of(path)? {
        let mut data = Vec::new();
        file.read_to_end(&mut data).with_context(said)?;
        return plain.pixels(&data).with_context(said);
    }
    reader(path)?.decode().with_context(said)
}

/// What a file's header says of its picture, its pixels unread.
pub fn head(path: impl AsRef<Path>) -> Result<Head> {
    let path = path.as_ref();
    if let Some((p, _)) = Plain::of(path)? {
        return Ok(Head { format: ImageFormat::Dds, size: p.size, alpha: p.masks[3] != 0, float: false });
    }
    let r = reader(path)?;
    let format = r.format().with_context(|| format!("{}: no picture mk reads", path.display()))?;
    let d = r.into_decoder().with_context(|| path.display().to_string())?;
    let float = matches!(format, ImageFormat::OpenExr | ImageFormat::Hdr);
    Ok(Head { format, size: d.dimensions().into(), alpha: d.color_type().has_alpha(), float })
}

fn reader(path: &Path) -> Result<ImageReader<BufReader<File>>> {
    let said = || path.display().to_string();
    let mut r = ImageReader::open(path).with_context(said)?.with_guessed_format().with_context(said)?;
    if r.format().is_none() {
        r.set_format(ImageFormat::Tga);
    }
    Ok(r)
}

/// A DDS whose pixels are not compressed: numbers of `bytes` bytes, each colour the bits its mask names.
struct Plain {
    size: [u32; 2],
    bytes: usize,
    /// Red, green, blue, alpha (0: the file has none).
    masks: [u32; 4],
}

impl Plain {
    /// The file's header when it is one, and the file at its first pixel.
    fn of(path: &Path) -> Result<Option<(Plain, File)>> {
        let mut file = File::open(path).with_context(|| path.display().to_string())?;
        let mut head = [0; 128];
        if file.read_exact(&mut head).is_err() || !head.starts_with(b"DDS ") {
            return Ok(None);
        }
        let word = |at: usize| u32::from_le_bytes(head[at..at + 4].try_into().unwrap());
        let flags = word(80);
        if flags & 0x4 != 0 {
            return Ok(None); // compressed blocks
        }
        let bits = word(88);
        ensure!(flags & 0x2_0040 != 0 && matches!(bits, 8 | 16 | 24 | 32), "{}: a DDS of a kind mk does not read", path.display());
        let grey = flags & 0x40 == 0;
        let mask = |i: usize| word(if grey { 92 } else { 92 + 4 * i });
        let masks = [mask(0), mask(1), mask(2), if flags & 1 != 0 { word(104) } else { 0 }];
        Ok(Some((Plain { size: [word(16), word(12)], bytes: bits as usize / 8, masks }, file)))
    }

    fn pixels(&self, data: &[u8]) -> Result<DynamicImage> {
        let [w, h] = self.size;
        let need = w as usize * h as usize * self.bytes;
        ensure!(data.len() >= need, "the DDS ends early");
        let part = |v: u32, mask: u32| match mask {
            0 => 0,
            m => {
                let (top, got) = (u64::from(m >> m.trailing_zeros()), u64::from((v & m) >> m.trailing_zeros()));
                ((got * 255 + top / 2) / top) as u8
            }
        };
        let mut out = Vec::with_capacity(w as usize * h as usize * 4);
        for px in data[..need].chunks_exact(self.bytes) {
            let v = px.iter().rev().fold(0, |v, b| v << 8 | u32::from(*b));
            let [r, g, b, a] = self.masks;
            out.extend([part(v, r), part(v, g), part(v, b), if a == 0 { 255 } else { part(v, a) }]);
        }
        Ok(RgbaImage::from_raw(w, h, out).expect("as many pixels as its size").into())
    }
}

/// A drawn picture's samples (its rows top first) as a file holds them.
pub struct Samples<'a> {
    size: [u32; 2],
    color: ExtendedColorType,
    bytes: Cow<'a, [u8]>,
}

impl<'a> Samples<'a> {
    pub fn bytes(size: [u32; 2], px: &'a [[u8; 4]]) -> Samples<'a> {
        Samples { size, color: ExtendedColorType::Rgba8, bytes: Cow::Borrowed(px.as_flattened()) }
    }

    /// In a file a number is a whole one: 16 bits hold what 32 float bits show.
    pub fn floats(size: [u32; 2], px: &[[f32; 4]]) -> Samples<'a> {
        let deep = |x: &f32| ((x.clamp(0.0, 1.0) * 65535.0).round_ties_even() as u16).to_ne_bytes();
        Samples { size, color: ExtendedColorType::Rgba16, bytes: px.as_flattened().iter().flat_map(deep).collect() }
    }

    /// The hash of what it shows, which names its file.
    pub fn hash(&self) -> blake3::Hash {
        let mut h = blake3::Hasher::new();
        h.update(bytemuck::cast_slice(&self.size));
        h.update(&[u8::from(self.color == ExtendedColorType::Rgba16)]);
        h.update(&self.bytes);
        h.finalize()
    }

    /// Its PNG, packed fast.
    pub fn png(&self) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        PngEncoder::new_with_quality(&mut out, CompressionType::Fast, FilterType::Sub).write_image(&self.bytes, self.size[0], self.size[1], self.color)?;
        out.shrink_to_fit();
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A model's texture is what its content says, whatever it is called.
    #[test]
    fn a_picture_is_read_by_its_content() {
        let dir = std::env::temp_dir().join(format!("mk_picture_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut dds = vec![0; 128];
        dds[..4].copy_from_slice(b"DDS ");
        for (at, v) in [(12, 1u32), (16, 2), (80, 0x41), (88, 32), (92, 0xff_0000), (96, 0xff00), (100, 0xff), (104, 0xff00_0000)] {
            dds[at..at + 4].copy_from_slice(&v.to_le_bytes());
        }
        dds.extend([10, 20, 30, 40, 50, 60, 70, 80]); // blue, green, red, alpha
        let named = dir.join("eye.bmp");
        std::fs::write(&named, &dds).unwrap();
        assert_eq!(open(&named).unwrap().into_rgba8().into_raw(), [30, 20, 10, 40, 70, 60, 50, 80]);
        let h = head(&named).unwrap();
        assert_eq!((h.size, h.alpha, h.format), ([2, 1], true, ImageFormat::Dds));

        let sphere = dir.join("hair.spa");
        RgbaImage::from_pixel(3, 2, image::Rgba([1, 2, 3, 255])).save_with_format(&sphere, ImageFormat::Bmp).unwrap();
        assert_eq!(head(&sphere).unwrap().size, [3, 2]);
        std::fs::write(dir.join("notes.png"), "no picture").unwrap();
        assert!(open(&dir.join("notes.png")).is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }
}
