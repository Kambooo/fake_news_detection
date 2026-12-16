import { useEffect, useState } from "react";

import API from "./api";

/**
 * Which models the API has loaded, from GET /health.
 * Returns { loaded: Set | null, errors: {}, claimCheck: {} | null }; loaded is
 * null until known (or if /health fails), in which case callers should offer
 * every model. claimCheck is /health's claim_check entry ({available, reason,
 * sources, ...}), or null while unknown.
 */
export function useModelStatus() {
  const [status, setStatus] = useState({ loaded: null, errors: {}, claimCheck: null });

  useEffect(() => {
    let active = true;
    API.get("/health")
      .then((r) => {
        if (active) {
          setStatus({
            loaded: new Set(r.data.models_loaded),
            errors: r.data.model_errors ?? {},
            claimCheck: r.data.claim_check ?? null,
          });
        }
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, []);

  return status;
}
