# Thư viện cần thiết
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, confusion_matrix
from sklearn.datasets import load_diabetes
 
np.random.seed(0)
 
# ===== BÀI 1: Dự đoán giá bán nhà theo diện tích =====
 
def tao_du_lieu(n, do_nhieu, so_bien=1):
    """Sinh dữ liệu nhà: diện tích (m2), các biến phụ và giá bán (triệu VND)"""
    dien_tich = np.random.uniform(30, 200, n)
    X = {"dien_tich": dien_tich}
    gia = 500 + 25 * dien_tich
    if so_bien >= 2:   # số phòng ngủ
        X["phong_ngu"] = np.random.randint(1, 6, n)
        gia += 150 * X["phong_ngu"]
    if so_bien >= 3:   # khoảng cách đến trung tâm (km)
        X["khoang_cach"] = np.random.uniform(1, 20, n)
        gia -= 40 * X["khoang_cach"]
    X = pd.DataFrame(X)
    y = gia + np.random.randn(n) * do_nhieu
    return X, y
 
def chay_mo_hinh(X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LinearRegression().fit(X_train, y_train)
    y_pred = model.predict(X_test)
    return model, mean_squared_error(y_test, y_pred), r2_score(y_test, y_pred)
 
# 1. Mô hình hồi quy tuyến tính đơn giản: Giá bán ~ Diện tích
X, y = tao_du_lieu(100, do_nhieu=100)
model, mse, r2 = chay_mo_hinh(X, y)
print(f"1. 100 mẫu: hệ số chặn = {model.intercept_:.1f}, hệ số góc = {model.coef_[0]:.2f}, "
      f"MSE = {mse:.1f}, R^2 = {r2:.3f}")
 
# 2. Thêm số lượng dữ liệu và độ nhiễu
for n, do_nhieu in [(100, 100), (1000, 100), (1000, 300), (1000, 600)]:
    X, y = tao_du_lieu(n, do_nhieu)
    _, mse, r2 = chay_mo_hinh(X, y)
    print(f"2. n = {n}, nhiễu = {do_nhieu}: MSE = {mse:.1f}, R^2 = {r2:.3f}")
 
# 3. Thêm các biến đầu vào khác
for so_bien in [1, 2, 3]:
    X, y = tao_du_lieu(1000, do_nhieu=100, so_bien=so_bien)
    model, mse, r2 = chay_mo_hinh(X, y)
    print(f"3. {so_bien} biến ({', '.join(X.columns)}): MSE = {mse:.1f}, R^2 = {r2:.3f}")