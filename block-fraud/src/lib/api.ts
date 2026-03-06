// src/lib/api.ts
import axios from 'axios';

const API_BASE = import.meta.env.VITE_API_BASE || 'http://localhost:8000';

export interface RegisterData {
  email: string;
  password: string;
}

export interface LoginData {
  username: string; // FastAPI OAuth2 expects 'username' field
  password: string;
}

export interface AuthResponse {
  access_token?: string;
  role?: 'admin' | 'user';
  detail?: string; // Optional property for error messages
}

export function getAuthToken() {
  return localStorage.getItem('jwt');
}

export function setAuthToken(token: string) {
  localStorage.setItem('jwt', token);
}

export function clearAuthToken() {
  localStorage.removeItem('jwt');
}

export async function register(data: RegisterData) {
  try {
    const res = await axios.post(`${API_BASE}/api/auth/register`, data, {
      validateStatus: () => true,
    });
    return res;
  } catch (err) {
    throw err;
  }
}

export async function login(data: LoginData) {
  try {
    const res = await axios.post<AuthResponse>(`${API_BASE}/api/auth/login`, data, {
      headers: { 'Content-Type': 'application/json' },
      validateStatus: () => true,
    });
    return res;
  } catch (err) {
    throw err;
  }
}

export function authHeader() {
  const token = getAuthToken();
  return token ? { Authorization: `Bearer ${token}` } : {};
}

export async function fetchProtected(url: string, options: any = {}) {
  const headers = { ...authHeader(), ...(options.headers || {}) };
  return axios({ ...options, url: `${API_BASE}${url}`, headers });
}
