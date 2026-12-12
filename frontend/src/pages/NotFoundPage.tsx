import { Link } from 'react-router-dom';
import { Compass } from 'lucide-react';
import { EmptyState } from '@/components/ui';

export default function NotFoundPage() {
  return (
    <EmptyState
      icon={<Compass size={18} />}
      title="Page not found"
      description="This address does not match any section of YieldGuard AI."
      action={<Link to="/" className="mono" style={{ color: 'var(--yg-teal)' }}>Return to Overview</Link>}
    />
  );
}
