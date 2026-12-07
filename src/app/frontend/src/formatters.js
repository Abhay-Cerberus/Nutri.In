export function formatRange(rangePair, unit = "") {
  if (!Array.isArray(rangePair) || rangePair.length !== 2) {
    return "—";
  }
  const suffix = unit ? ` ${unit}` : "";
  return `${Number(rangePair[0]).toFixed(1)}–${Number(rangePair[1]).toFixed(1)}${suffix}`;
}

export function formatServingUnitLabel(unitKey, grams) {
  const clean = String(unitKey).replace(/_/g, " ");
  return `${clean} (${grams}g)`;
}

export function computeMacroEnergyShares(nutrition) {
  if (!nutrition) {
    return { proteinPct: 0, carbsPct: 0, fatPct: 0 };
  }
  const pKcal = Number(nutrition.protein_g || 0) * 4;
  const cKcal = Number(nutrition.carbs_g || 0) * 4;
  const fKcal = Number(nutrition.fat_g || 0) * 9;
  const total = pKcal + cKcal + fKcal;
  if (total <= 0) {
    return { proteinPct: 0, carbsPct: 0, fatPct: 0 };
  }
  return {
    proteinPct: Math.round((pKcal / total) * 100),
    carbsPct: Math.round((cKcal / total) * 100),
    fatPct: Math.round((fKcal / total) * 100),
  };
}
