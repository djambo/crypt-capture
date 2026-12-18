// Shared sensor color palette and sRGB/linear helpers for 1..N Azure Kinect DK units.
// First 3 colors match the Kinect Hologram studio palette (K0 cyan, K1 amber, K2 mint).

export const MAX_SHADER_SENSORS = 8;

export const SENSOR_PALETTE = [
  { hex: '#4ce0ff', srgb: [0.298, 0.878, 1.000], lumBalance: 1.00 }, // K0
  { hex: '#ffb454', srgb: [1.000, 0.706, 0.329], lumBalance: 1.08 }, // K1
  { hex: '#52f2b0', srgb: [0.322, 0.949, 0.690], lumBalance: 0.94 }, // K2
  { hex: '#ff6f91', srgb: [1.000, 0.435, 0.569], lumBalance: 1.06 }, // K3
  { hex: '#9b8cff', srgb: [0.608, 0.549, 1.000], lumBalance: 1.04 }, // K4
  { hex: '#ffe066', srgb: [1.000, 0.878, 0.400], lumBalance: 0.92 }, // K5
  { hex: '#63b3ff', srgb: [0.388, 0.702, 1.000], lumBalance: 1.02 }, // K6
  { hex: '#ff9666', srgb: [1.000, 0.588, 0.400], lumBalance: 1.04 }, // K7
];

export function srgbChToLin(c) {
  const v = c < 0 ? 0 : (c > 1 ? 1 : c);
  return v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4);
}

export function srgbToLin3(rgb) {
  return [srgbChToLin(rgb[0]), srgbChToLin(rgb[1]), srgbChToLin(rgb[2])];
}

export function getSensorStyle(indexOrId, override = null) {
  const n = Number.isFinite(Number(indexOrId)) ? Math.abs(Math.trunc(Number(indexOrId))) : 0;
  const base = SENSOR_PALETTE[n % SENSOR_PALETTE.length];
  const srgb = (override && Array.isArray(override.color_rgb) && override.color_rgb.length === 3)
    ? override.color_rgb
    : base.srgb;
  const hex = (override && typeof override.color_hex === 'string')
    ? override.color_hex
    : base.hex;
  return {
    hex,
    srgb: [srgb[0], srgb[1], srgb[2]],
    linear: srgbToLin3(srgb),
    lumBalance: base.lumBalance,
  };
}
