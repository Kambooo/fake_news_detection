import { useEffect, useState } from "react";

import API from "./api";

/**
 * Which models the API has loaded, from GET /health.
 * Returns { loaded: Set | null, errors: {} }; loaded is null until known (or if
 * /health fails), in which case callers should offer every model.
 */
export function useModelStatus() {
  const [status, setStatus] = useState({ loaded: null, errors: {} });

  useEffect(() => {
    let active = true;
    API.get("/health")
      .then((r) => {
        if (active) {
          setStatus({ loaded: new Set(r.data.models_loaded), errors: r.data.model_errors ?? {} });
        }
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, []);

  return status;
}
