import { FEATURE_COLUMNS } from "./features";

export type SampleRow = Record<string, number>;

export interface SampleSet {
  legit: SampleRow[];
  fraud: SampleRow[];
}

function isRowList(value: unknown): value is SampleRow[] {
  return (
    Array.isArray(value) &&
    value.every(
      (row) =>
        typeof row === "object" &&
        row !== null &&
        FEATURE_COLUMNS.every((column) => typeof (row as SampleRow)[column] === "number"),
    )
  );
}

/** Loads /samples.json. Resolves to null when the file is missing or malformed. */
export async function fetchSamples(url = "/samples.json"): Promise<SampleSet | null> {
  try {
    const response = await fetch(url, { cache: "no-store" });
    if (!response.ok) return null;
    const body = (await response.json()) as Partial<SampleSet>;
    if (!isRowList(body.legit) || !isRowList(body.fraud)) return null;
    return { legit: body.legit, fraud: body.fraud };
  } catch {
    return null;
  }
}

export function pickRandom<T>(items: readonly T[], rng: () => number = Math.random): T | undefined {
  if (items.length === 0) return undefined;
  return items[Math.min(items.length - 1, Math.floor(rng() * items.length))];
}

/** Converts a sample row to string form values (full precision) for the 29 inputs. */
export function toFormValues(row: SampleRow): Record<string, string> {
  return Object.fromEntries(FEATURE_COLUMNS.map((column) => [column, String(row[column])]));
}
