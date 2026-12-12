import type { PredictedClass } from '@/types/ml';

export type ColumnKind = 'sensor' | 'target' | 'metadata';

export interface DatasetColumn {
  name: string;
  kind: ColumnKind;
}

export interface ParsedDataset {
  fileName: string;
  sizeBytes: number;
  delimiter: string;
  rowCount: number;
  columns: DatasetColumn[];
  /** Indexes into `columns` that hold sensor values. */
  sensorIdx: number[];
  /** Per column: numeric values with NaN for missing (sensor columns only). */
  values: Array<Float64Array | null>;
  /** Per column: raw text (metadata columns only). */
  text: Array<string[] | null>;
  target: { column: string; values: Array<PredictedClass | null>; failCount: number; passCount: number } | null;
  /** Why a target is unavailable, when a candidate column existed but could not be used. */
  targetNote: string | null;
  missingCells: number;
  sensorCells: number;
}

export class DatasetError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'DatasetError';
  }
}
