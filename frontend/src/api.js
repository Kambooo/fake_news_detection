import axios from "axios";

// Set VITE_API_URL at build time (docker-compose does) to point elsewhere.
const API = axios.create({
  baseURL: import.meta.env.VITE_API_URL ?? "http://127.0.0.1:8000",
});

export default API;
