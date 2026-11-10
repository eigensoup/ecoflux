//! Single-band GeoTIFF input and output, in pure Rust.
//!
//! Georeferencing is carried through untouched: the GeoTIFF tags (pixel scale, tie points or
//! transformation matrix, GeoKey directory and its parameters, GDAL nodata) of an input raster
//! are written unchanged to outputs on the same grid. No projection is done here.

use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::path::Path;

use tiff::decoder::{Decoder, DecodingResult, Limits, ifd::Value};
use tiff::encoder::{Compression, DeflateLevel, Predictor, TiffEncoder, colortype};
use tiff::tags::Tag;

use crate::{Error, Result};

const PIXEL_SCALE: u16 = 33550;
const TIEPOINT: u16 = 33922;
const TRANSFORMATION: u16 = 34264;
const GEO_KEYS: u16 = 34735;
const GEO_DOUBLES: u16 = 34736;
const GEO_ASCII: u16 = 34737;
const NODATA: u16 = 42113;

/// Georeferencing tags of a GeoTIFF.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Georef {
    pub pixel_scale: Option<Vec<f64>>,
    pub tiepoint: Option<Vec<f64>>,
    pub transformation: Option<Vec<f64>>,
    pub geo_keys: Option<Vec<u16>>,
    pub geo_doubles: Option<Vec<f64>>,
    pub geo_ascii: Option<String>,
    pub nodata: Option<String>,
}

impl Georef {
    /// The affine transform `(a, b, c, d, e, f)`: `x = a·col + b·row + c`, `y = d·col + e·row + f`,
    /// for pixel corners.
    pub fn affine(&self) -> Option<[f64; 6]> {
        if let Some(m) = &self.transformation {
            if m.len() >= 8 {
                return Some([m[0], m[1], m[3], m[4], m[5], m[7]]);
            }
        }
        let (s, t) = (self.pixel_scale.as_ref()?, self.tiepoint.as_ref()?);
        if s.len() < 2 || t.len() < 6 {
            return None;
        }
        Some([s[0], 0.0, t[3] - t[0] * s[0], 0.0, -s[1], t[4] + t[1] * s[1]])
    }

    /// Pixel size `(|a|, |e|)` in CRS units, if the grid is axis-aligned.
    pub fn pixel_size(&self) -> Option<(f64, f64)> {
        let a = self.affine()?;
        (a[1] == 0.0 && a[3] == 0.0).then(|| (a[0].abs(), a[4].abs()))
    }

    pub fn nodata_value(&self) -> Option<f64> {
        self.nodata.as_ref()?.trim_end_matches('\0').trim().parse().ok()
    }
}

/// Pixel values of a raster band.
#[derive(Clone, Debug)]
pub enum Data {
    U8(Vec<u8>),
    U16(Vec<u16>),
    U32(Vec<u32>),
    I16(Vec<i16>),
    I32(Vec<i32>),
    F32(Vec<f32>),
    F64(Vec<f64>),
}

impl Data {
    pub fn len(&self) -> usize {
        match self {
            Data::U8(v) => v.len(),
            Data::U16(v) => v.len(),
            Data::U32(v) => v.len(),
            Data::I16(v) => v.len(),
            Data::I32(v) => v.len(),
            Data::F32(v) => v.len(),
            Data::F64(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn type_name(&self) -> &'static str {
        match self {
            Data::U8(_) => "u8",
            Data::U16(_) => "u16",
            Data::U32(_) => "u32",
            Data::I16(_) => "i16",
            Data::I32(_) => "i32",
            Data::F32(_) => "f32",
            Data::F64(_) => "f64",
        }
    }

    /// Values as f32.
    pub fn to_f32(&self) -> Vec<f32> {
        match self {
            Data::U8(v) => v.iter().map(|&x| x as f32).collect(),
            Data::U16(v) => v.iter().map(|&x| x as f32).collect(),
            Data::U32(v) => v.iter().map(|&x| x as f32).collect(),
            Data::I16(v) => v.iter().map(|&x| x as f32).collect(),
            Data::I32(v) => v.iter().map(|&x| x as f32).collect(),
            Data::F32(v) => v.clone(),
            Data::F64(v) => v.iter().map(|&x| x as f32).collect(),
        }
    }

    /// Values as u16 class codes (integer rasters only; values must fit).
    pub fn to_codes(&self) -> Result<Vec<u16>> {
        let bad = || Error::Invalid("land-cover codes must be integers in 0..=65535".into());
        match self {
            Data::U8(v) => Ok(v.iter().map(|&x| x as u16).collect()),
            Data::U16(v) => Ok(v.clone()),
            Data::U32(v) => v.iter().map(|&x| u16::try_from(x).map_err(|_| bad())).collect(),
            Data::I16(v) => v.iter().map(|&x| u16::try_from(x).map_err(|_| bad())).collect(),
            Data::I32(v) => v.iter().map(|&x| u16::try_from(x).map_err(|_| bad())).collect(),
            Data::F32(_) | Data::F64(_) => Err(bad()),
        }
    }
}

/// A single-band raster with its georeferencing.
#[derive(Clone, Debug)]
pub struct Raster {
    pub rows: usize,
    pub cols: usize,
    pub data: Data,
    pub georef: Georef,
}

fn f64s(v: Value) -> Option<Vec<f64>> {
    v.into_f64_vec().ok()
}

/// Read the first band of a (Geo)TIFF.
pub fn read(path: impl AsRef<Path>) -> Result<Raster> {
    let path = path.as_ref();
    let file = File::open(path).map_err(|e| Error::Invalid(format!("{}: {e}", path.display())))?;
    let mut dec = Decoder::new(BufReader::new(file))?.with_limits(Limits::unlimited());
    let (w, h) = dec.dimensions()?;
    let mut tag = |t: u16| dec.find_tag(Tag::Unknown(t)).ok().flatten();
    let georef = Georef {
        pixel_scale: tag(PIXEL_SCALE).and_then(f64s),
        tiepoint: tag(TIEPOINT).and_then(f64s),
        transformation: tag(TRANSFORMATION).and_then(f64s),
        geo_keys: tag(GEO_KEYS).and_then(|v| v.into_u16_vec().ok()),
        geo_doubles: tag(GEO_DOUBLES).and_then(f64s),
        geo_ascii: tag(GEO_ASCII).and_then(|v| v.into_string().ok()),
        nodata: tag(NODATA).and_then(|v| v.into_string().ok()),
    };
    let data = match dec.read_image()? {
        DecodingResult::U8(v) => Data::U8(v),
        DecodingResult::U16(v) => Data::U16(v),
        DecodingResult::U32(v) => Data::U32(v),
        DecodingResult::I16(v) => Data::I16(v),
        DecodingResult::I32(v) => Data::I32(v),
        DecodingResult::F32(v) => Data::F32(v),
        DecodingResult::F64(v) => Data::F64(v),
        _ => return Err(Error::Invalid(format!("{}: unsupported sample type", path.display()))),
    };
    let (rows, cols) = (h as usize, w as usize);
    if data.len() != rows * cols {
        return Err(Error::Invalid(format!(
            "{}: expected one band of {rows}x{cols}; got {} samples (multi-band rasters are not supported)",
            path.display(),
            data.len()
        )));
    }
    Ok(Raster { rows, cols, data, georef })
}

/// Write a single-band raster (deflate-compressed; BigTIFF above 2 GB) with `georef`.
pub fn write(path: impl AsRef<Path>, rows: usize, cols: usize, data: &Data, georef: &Georef) -> Result<()> {
    if data.len() != rows * cols {
        return Err(Error::Invalid("data length does not match the grid".into()));
    }
    let bytes = data.len()
        * match data {
            Data::U8(_) => 1,
            Data::U16(_) | Data::I16(_) => 2,
            Data::F64(_) => 8,
            _ => 4,
        };
    let file = BufWriter::new(File::create(path.as_ref())?);
    if bytes > (1 << 31) {
        let enc = TiffEncoder::new_big(file)?;
        write_with(enc, rows, cols, data, georef)
    } else {
        let enc = TiffEncoder::new(file)?;
        write_with(enc, rows, cols, data, georef)
    }
}

fn write_with<W: std::io::Write + std::io::Seek, K: tiff::encoder::TiffKind>(
    enc: TiffEncoder<W, K>,
    rows: usize,
    cols: usize,
    data: &Data,
    georef: &Georef,
) -> Result<()> {
    let enc = enc.with_compression(Compression::Deflate(DeflateLevel::Fast));
    let (w, h) = (cols as u32, rows as u32);
    macro_rules! put {
        ($ct:ty, $v:expr, $pred:expr) => {{
            let mut enc = enc.with_predictor($pred);
            let mut img = enc.new_image::<$ct>(w, h)?;
            tags(img.encoder(), georef)?;
            img.write_data($v)?;
        }};
    }
    match data {
        Data::U8(v) => put!(colortype::Gray8, v, Predictor::Horizontal),
        Data::U16(v) => put!(colortype::Gray16, v, Predictor::Horizontal),
        Data::U32(v) => put!(colortype::Gray32, v, Predictor::Horizontal),
        Data::I16(v) => put!(colortype::GrayI16, v, Predictor::Horizontal),
        Data::I32(v) => put!(colortype::GrayI32, v, Predictor::Horizontal),
        Data::F32(v) => put!(colortype::Gray32Float, v, Predictor::None),
        Data::F64(v) => put!(colortype::Gray64Float, v, Predictor::None),
    }
    Ok(())
}

fn tags<W: std::io::Write + std::io::Seek, K: tiff::encoder::TiffKind>(
    enc: &mut tiff::encoder::DirectoryEncoder<'_, W, K>,
    g: &Georef,
) -> Result<()> {
    if let Some(v) = &g.pixel_scale {
        enc.write_tag(Tag::Unknown(PIXEL_SCALE), &v[..])?;
    }
    if let Some(v) = &g.tiepoint {
        enc.write_tag(Tag::Unknown(TIEPOINT), &v[..])?;
    }
    if let Some(v) = &g.transformation {
        enc.write_tag(Tag::Unknown(TRANSFORMATION), &v[..])?;
    }
    if let Some(v) = &g.geo_keys {
        enc.write_tag(Tag::Unknown(GEO_KEYS), &v[..])?;
    }
    if let Some(v) = &g.geo_doubles {
        enc.write_tag(Tag::Unknown(GEO_DOUBLES), &v[..])?;
    }
    if let Some(v) = &g.geo_ascii {
        enc.write_tag(Tag::Unknown(GEO_ASCII), v.trim_end_matches('\0'))?;
    }
    if let Some(v) = &g.nodata {
        enc.write_tag(Tag::Unknown(NODATA), v.trim_end_matches('\0'))?;
    }
    Ok(())
}
