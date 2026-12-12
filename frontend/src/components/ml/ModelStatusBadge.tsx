import { Badge, Tooltip } from '@/components/ui';
import type { ModelStatus } from '@/types/ml';

const COPY: Record<ModelStatus, { tone: 'idle' | 'info' | 'ok'; text: string }> = {
  candidate: { tone: 'idle', text: 'Candidate: trained but not yet validated.' },
  validated: { tone: 'info', text: 'Validated: evaluated on labelled data by the team.' },
  active: { tone: 'ok', text: 'Active: designated by the backend as the model in use. This is a registry state, not a product-approval claim.' },
  experimental: { tone: 'info', text: 'Experimental: development-only model, not production validated.' },
};

export function ModelStatusBadge({ status }: { status: ModelStatus }) {
  const c = COPY[status];
  return (
    <Tooltip content={c.text} side="bottom">
      <span tabIndex={0} style={{ display: 'inline-flex' }}><Badge tone={c.tone}>{status[0]!.toUpperCase() + status.slice(1)}</Badge></span>
    </Tooltip>
  );
}
