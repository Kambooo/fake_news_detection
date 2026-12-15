/** Grey placeholder blocks shown while data loads. */
export function Skeleton({ className = "h-4 w-full" }) {
  return <div className={`animate-pulse rounded bg-surface-2 ${className}`} aria-hidden="true" />;
}

export function SkeletonTiles({ count = 4 }) {
  return (
    <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4" role="status" aria-label="Loading">
      {Array.from({ length: count }, (_, i) => (
        <div key={i} className="card space-y-3">
          <Skeleton className="h-4 w-24" />
          <Skeleton className="h-8 w-16" />
        </div>
      ))}
    </div>
  );
}

export function SkeletonCard({ lines = 5, className = "" }) {
  return (
    <div className={`card space-y-3 ${className}`} role="status" aria-label="Loading">
      <Skeleton className="h-5 w-40" />
      {Array.from({ length: lines }, (_, i) => (
        <Skeleton key={i} className={`h-4 ${i % 2 ? "w-4/5" : "w-full"}`} />
      ))}
    </div>
  );
}
