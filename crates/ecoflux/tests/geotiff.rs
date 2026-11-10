use ecoflux::geotiff::{self, Data, Georef};

#[test]
fn roundtrip_keeps_values_and_georef() {
    let dir = std::env::temp_dir().join(format!("ecoflux-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let g = Georef {
        pixel_scale: Some(vec![300.0, 300.0, 0.0]),
        tiepoint: Some(vec![0.0, 0.0, 0.0, -2_000_000.0, 3_000_000.0, 0.0]),
        geo_keys: Some(vec![1, 1, 0, 1, 3072, 0, 1, 5070]),
        nodata: Some("0".into()),
        ..Georef::default()
    };
    let (rows, cols) = (37, 53);
    for data in [
        Data::F32((0..rows * cols).map(|i| i as f32 * 0.25).collect()),
        Data::U16((0..rows * cols).map(|i| (i % 400) as u16).collect()),
        Data::U8((0..rows * cols).map(|i| (i % 2) as u8).collect()),
    ] {
        let path = dir.join(format!("{}.tif", data.type_name()));
        geotiff::write(&path, rows, cols, &data, &g).unwrap();
        let r = geotiff::read(&path).unwrap();
        assert_eq!((r.rows, r.cols), (rows, cols));
        assert_eq!(r.data.to_f32(), data.to_f32());
        assert_eq!(r.georef.pixel_scale, g.pixel_scale);
        assert_eq!(r.georef.tiepoint, g.tiepoint);
        assert_eq!(r.georef.geo_keys, g.geo_keys);
        assert_eq!(r.georef.nodata_value(), Some(0.0));
        assert_eq!(r.georef.affine(), Some([300.0, 0.0, -2_000_000.0, 0.0, -300.0, 3_000_000.0]));
    }
    std::fs::remove_dir_all(&dir).ok();
}
