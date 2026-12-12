import { describe, expect, it } from 'vitest';
import type { ModelVersion } from '@/types/ml';
import { detectDelimiter, parseCsv } from './csv';
import { autoMap, buildFeatureVector, mappingKey, mappingStatus, positionalMap, rowEligibility } from './mapping';
import { parseDataset } from './parseDataset';
import { columnStats, histogram, pearson, percentileRank } from './stats';
import { DatasetError } from './types';

const file = (text: string, name = 'd.csv') => new File([text], name, { type: 'text/csv' });

describe('csv parser', () => {
  it('handles quotes, escaped quotes, embedded delimiters and CRLF', () => {
    expect(parseCsv('a,b\r\n"x,1","he said ""hi"""\r\n', ',')).toEqual([['a', 'b'], ['x,1', 'he said "hi"']]);
  });
  it('detects the delimiter', () => {
    expect(detectDelimiter('a;b;c\n1;2;3')).toBe(';');
    expect(detectDelimiter('a\tb\tc')).toBe('\t');
    expect(detectDelimiter('"a,b";c;d')).toBe(';');
  });
});

describe('dataset parsing and validation', () => {
  it('parses sensors, metadata, missing values and a pass/fail label', async () => {
    const ds = await parseDataset(file('Time,s1,s2,label\n2008-07-19 10:00,1,NaN,-1\n2008-07-19 10:05,2,3.5,1\n2008-07-19 10:10,,4,1\n'));
    expect(ds.rowCount).toBe(3);
    expect(ds.columns.map((c) => c.kind)).toEqual(['metadata', 'sensor', 'sensor', 'target']);
    expect(ds.missingCells).toBe(2);
    expect(ds.target).toMatchObject({ column: 'label', failCount: 2, passCount: 1 });
  });
  it.each([
    ['wrong extension', 'a,b\n1,2\n', 'd.txt', /\.csv/],
    ['empty file', '', 'd.csv', /empty/],
    ['header only', 'a,b\n', 'd.csv', /at least one data row/],
    ['duplicate column names', 'a,a\n1,2\n', 'd.csv', /more than once/],
    ['blank column name', 'a,\n1,2\n', 'd.csv', /no name/],
    ['ragged rows', 'a,b,c\n1,2,3\n4,5\n', 'd.csv', /do not have 3 values|does not have 3 values/],
    ['no numeric column', 'n,c\nx,y\nz,w\n', 'd.csv', /No numeric sensor/],
    ['binary data', 'a,b\n1,\u00002\n', 'd.csv', /binary/],
  ])('rejects %s with a specific message', async (_n, text, name, msg) => {
    await expect(parseDataset(file(text, name))).rejects.toThrow(DatasetError);
    await expect(parseDataset(file(text, name))).rejects.toThrow(msg);
  });
  it('keeps an unrecognised label column as metadata and says why', async () => {
    const ds = await parseDataset(file('label,a\nmaybe,1\nyes,2\n'));
    expect(ds.target).toBeNull();
    expect(ds.targetNote).toMatch(/other than pass\/fail/);
    expect(ds.columns[0]!.kind).toBe('metadata');
  });
});

const model = (features: string[], max: number | null = 0.5): ModelVersion => ({
  version: 'm-1', family: 'x', label: 'x', selectedFinal: false, status: 'candidate', config: {}, trainedAt: null, evaluatedAt: null, evaluationDatasetId: null,
  features, preprocessing: [], threshold: 0.1, probabilityCalibrated: null, explanationSupported: false, maxMissingFraction: max, metrics: null,
});

describe('feature mapping', () => {
  it('maps exact names only, never by guesswork', async () => {
    const ds = await parseDataset(file('a,b,Feature_C\n1,2,3\n'));
    expect(autoMap(['a', 'b', 'feature_c'], ds)).toEqual({ a: 'a', b: 'b' });
  });
  it('positional mapping requires equal counts', async () => {
    const ds = await parseDataset(file('x,y\n1,2\n'));
    expect(positionalMap(['f1', 'f2'], ds)).toEqual({ f1: 'x', f2: 'y' });
    expect(positionalMap(['f1'], ds)).toBeNull();
  });
  it('reports unmapped features and duplicate assignments', async () => {
    const ds = await parseDataset(file('x,y,z\n1,2,3\n'));
    expect(mappingStatus(['f1', 'f2', 'f3'], { f1: 'x', f2: 'x' }, ds)).toMatchObject({ mapped: 2, unmappedFeatures: ['f3'], duplicates: ['x'], complete: false });
    expect(mappingStatus(['f1', 'f2'], { f1: 'x', f2: 'y' }, ds)).toMatchObject({ complete: true, unusedColumns: ['z'] });
  });
  it('builds vectors in model order with null for missing', async () => {
    const ds = await parseDataset(file('b,a\n2,NaN\n4,5\n'));
    expect(buildFeatureVector(ds, 0, model(['a', 'b']), { a: 'a', b: 'b' })).toEqual({ a: null, b: 2 });
    expect(Object.keys(buildFeatureVector(ds, 1, model(['b', 'a']), { a: 'a', b: 'b' }))).toEqual(['b', 'a']);
  });
  it('judges eligibility by the model limit', async () => {
    const ds = await parseDataset(file('a,b,c,d\n1,2,3,4\nNaN,NaN,NaN,4\n'));
    const map = { a: 'a', b: 'b', c: 'c', d: 'd' };
    const m = model(['a', 'b', 'c', 'd'], 0.5);
    expect(rowEligibility(ds, 0, m, map).eligible).toBe(true);
    const bad = rowEligibility(ds, 1, m, map);
    expect(bad.eligible).toBe(false);
    expect(bad.reason).toMatch(/75% .* at most 50%/);
    expect(rowEligibility(ds, 0, null, map).eligible).toBe(false);
  });
  it('shares one mapping between versions with identical features', () => {
    expect(mappingKey(model(['a', 'b']))).toBe(mappingKey({ ...model(['a', 'b']), version: 'm-2' }));
    expect(mappingKey(model(['a', 'b']))).not.toBe(mappingKey(model(['b', 'a'])));
  });
});

describe('statistics', () => {
  it('computes column statistics ignoring NaN', () => {
    const s = columnStats(Float64Array.from([1, 2, 3, NaN]));
    expect(s).toMatchObject({ n: 3, missing: 1, mean: 2, variance: 1, min: 1, max: 3, constant: false });
    expect(columnStats(Float64Array.from([5, 5, NaN])).constant).toBe(true);
    expect(columnStats(Float64Array.from([NaN])).mean).toBeNull();
  });
  it('builds histograms whose counts sum to the number of present values', () => {
    const h = histogram(Float64Array.from([1, 2, 3, 4, 5, NaN]), 4)!;
    expect(h.counts.reduce((a, b) => a + b, 0)).toBe(5);
    expect(h.edges).toHaveLength(5);
  });
  it('computes Pearson correlation and refuses degenerate cases', () => {
    expect(pearson(Float64Array.from([1, 2, 3, 4]), Float64Array.from([2, 4, 6, 8]))!.r).toBeCloseTo(1);
    expect(pearson(Float64Array.from([1, 2, 3, 4]), Float64Array.from([4, 3, 2, 1]))!.r).toBeCloseTo(-1);
    expect(pearson(Float64Array.from([1, 1, 1, 1]), Float64Array.from([1, 2, 3, 4]))).toBeNull();
    expect(pearson(Float64Array.from([1, NaN, 3]), Float64Array.from([1, 2, NaN]))).toBeNull();
  });
  it('computes percentile rank', () => {
    expect(percentileRank(Float64Array.from([1, 2, 3, 4]), 2)).toBe(0.5);
  });
});
