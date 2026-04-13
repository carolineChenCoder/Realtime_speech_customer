import axios from "axios";

export const httpClient = axios.create({
  baseURL: import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000/api/v1",
  timeout: 10000,
});

const AUTH_STORAGE_KEY = "vocust_ai_auth_session";
let isRedirectingToLogin = false;

export function setAuthToken(token: string | null, hotelCode?: string | null) {
  if (!token) {
    delete httpClient.defaults.headers.common.Authorization;
    delete httpClient.defaults.headers.common["X-Hotel-Code"];
    return;
  }

  httpClient.defaults.headers.common.Authorization = `Bearer ${token}`;

  if (hotelCode) {
    httpClient.defaults.headers.common["X-Hotel-Code"] = hotelCode;
  }
}

httpClient.interceptors.response.use(
  (response) => response,
  (error) => {
    if (axios.isAxiosError(error) && error.response?.status === 401) {
      const requestUrl = String(error.config?.url ?? "");
      const isLoginRequest = requestUrl.includes("/auth/login");

      if (!isLoginRequest) {
        setAuthToken(null, null);
        window.localStorage.removeItem(AUTH_STORAGE_KEY);

        if (!isRedirectingToLogin && window.location.pathname !== "/login") {
          isRedirectingToLogin = true;
          window.location.assign("/login");
        }
      }
    }

    return Promise.reject(error);
  }
);
