# -*- coding: utf-8 -*-
"""
根據CSV選擇性轉換憑證為圖片，並分離出黃金評估集 (論文高品質「格子」版)
"""
import os
import pandas as pd
from cryptography import x509
from cryptography.hazmat.backends import default_backend
import numpy as np
from PIL import Image
import shutil
import traceback
import time
import psutil
import matplotlib.pyplot as plt

# ==================== 配置 ====================
SUBJECT_ATTRS = [
    'commonName', 'countryName', 'stateOrProvinceName',
    'localityName', 'organizationName', 'organizationalUnitName',
    'jurisdictionCountryName', 'jurisdictionStateOrProvinceName',
    'businessCategory', 'serialNumber', 'jurisdictionLocalityName',
    'postalCode', 'streetAddress', 'emailAddress', 'subjectAltName',
    'Unknown_OID', 'dnQualifier'
]

ISSUER_ATTRS = [
    'countryName', 'organizationName', 'commonName',
    'stateOrProvinceName', 'localityName', 'organizationalUnitName',
    'emailAddress', 'subjectAltName', 'Unknown_OID', 'dnQualifier',
    'streetAddress'
]

EXTENSION_ATTRS = ['policy1', 'policy2']

IMG_WIDTH = 1280
IMG_HEIGHT = 30 
MAX_CHARS = 80 

# ==================== 核心函數 (保持不變) ====================

def read_certificate(pem_path):
    with open(pem_path, 'rb') as f:
        cert_data = f.read()
    cert = x509.load_pem_x509_certificate(cert_data, default_backend())
    return cert

def extract_name_attributes(name_obj):
    attrs = {}
    oid_map = {
        '2.5.4.3': 'commonName', '2.5.4.6': 'countryName', '2.5.4.7': 'localityName',
        '2.5.4.8': 'stateOrProvinceName', '2.5.4.9': 'streetAddress', '2.5.4.10': 'organizationName',
        '2.5.4.11': 'organizationalUnitName', '1.2.840.113549.1.9.1': 'emailAddress',
        '2.5.4.5': 'serialNumber', '2.5.4.15': 'businessCategory', '2.5.4.17': 'postalCode',
        '1.3.6.1.4.1.311.60.2.1.1': 'jurisdictionLocalityName',
        '1.3.6.1.4.1.311.60.2.1.2': 'jurisdictionStateOrProvinceName',
        '1.3.6.1.4.1.311.60.2.1.3': 'jurisdictionCountryName',
        '2.5.4.46': 'dnQualifier', '2.5.29.17': 'subjectAltName'
    }
    for attr in name_obj:
        oid_str = attr.oid.dotted_string
        attr_name = oid_map.get(oid_str, f'Unknown_OID')
        if attr_name == 'subjectAltName':
            try:
                value = attr.value.decode('utf-8') if isinstance(attr.value, bytes) else str(attr.value)
            except UnicodeDecodeError:
                value = repr(attr.value)
        else:
            value = str(attr.value)

        if attr_name in SUBJECT_ATTRS or attr_name in ISSUER_ATTRS:
            if attr_name != f'Unknown_OID' or attr_name in SUBJECT_ATTRS or attr_name in ISSUER_ATTRS :
                 attrs[attr_name] = value
    return attrs

def extract_extensions(cert):
    result = {}
    policies = []
    try:
        ext = cert.extensions.get_extension_for_oid(x509.oid.ExtensionOID.CERTIFICATE_POLICIES)
        if ext and hasattr(ext, 'value'):
             for policy in ext.value:
                  if hasattr(policy, 'policy_identifier'):
                       policies.append(policy.policy_identifier.dotted_string)
    except x509.ExtensionNotFound: pass
    except Exception as e: print(f"    [警告] 提取憑證政策時發生錯誤: {e}")

    for i, policy in enumerate(policies[:len(EXTENSION_ATTRS)], 1):
        result[f'policy{i}'] = policy

    try:
        san_ext = cert.extensions.get_extension_for_oid(x509.oid.ExtensionOID.SUBJECT_ALTERNATIVE_NAME)
        if san_ext and hasattr(san_ext, 'value'):
            san_values = []
            for name in san_ext.value:
                if isinstance(name, x509.DNSName): san_values.append(f"DNS:{name.value}")
                elif isinstance(name, x509.IPAddress): san_values.append(f"IP:{str(name.value)}")
                elif isinstance(name, x509.RFC822Name): san_values.append(f"Email:{name.value}")
                else:
                     try: san_values.append(f"Other:{str(name.value)}")
                     except Exception: san_values.append(f"Other:{repr(name)}")
            if san_values: result['subjectAltName'] = ";".join(san_values)
    except x509.ExtensionNotFound: pass
    return result

def text_to_binary_image_row(text, max_chars=MAX_CHARS):
    row = np.ones(IMG_WIDTH, dtype=np.uint8) * 255
    text = str(text)[:max_chars]
    for char_idx, char in enumerate(text):
        try:
            ascii_val = ord(char)
            binary_str = format(ascii_val, '016b')
            start_col = char_idx * 16
            for bit_idx, bit in enumerate(binary_str):
                col = start_col + bit_idx
                if col >= IMG_WIDTH: break
                if bit == '1': row[col] = 0
        except TypeError: continue
    return row

# ==================== 關鍵修改：格子化儲存函數 ====================

def cert_to_image(cert_path, output_path):
    """將單一 .pem 憑證轉換為高品質「正方形格子」圖片"""
    try:
        cert = read_certificate(cert_path)
        subject_attrs_name = extract_name_attributes(cert.subject)
        issuer_attrs_name = extract_name_attributes(cert.issuer)
        extension_attrs = extract_extensions(cert)

        subject_attrs = subject_attrs_name.copy()
        issuer_attrs = issuer_attrs_name.copy()

        if 'subjectAltName' in extension_attrs:
             if 'subjectAltName' in SUBJECT_ATTRS:
                  subject_attrs['subjectAltName'] = extension_attrs['subjectAltName']
             if 'subjectAltName' in ISSUER_ATTRS:
                  issuer_attrs['subjectAltName'] = extension_attrs['subjectAltName']

        img_array = np.ones((IMG_HEIGHT, IMG_WIDTH), dtype=np.uint8) * 255
        current_row_idx = 0

        # 填入屬性
        for attr_list, data in [(SUBJECT_ATTRS, subject_attrs), (ISSUER_ATTRS, issuer_attrs), (EXTENSION_ATTRS, extension_attrs)]:
            for attr_name in attr_list:
                if current_row_idx < IMG_HEIGHT:
                    if attr_name in data:
                        img_array[current_row_idx] = text_to_binary_image_row(data[attr_name])
                    current_row_idx += 1

        # ★★★ 修正點：確保格子效果 (Equal Aspect) ★★★
        # figsize 寬度設長一點 (20)，高度設小 (1)，配合 aspect='equal' 產出長條格子
        fig, ax = plt.subplots(figsize=(20, 1))
        
        # aspect='equal'：強制像素為 1:1 正方形格子
        # interpolation='nearest'：禁用模糊，保持銳利像素邊緣
        ax.imshow(img_array, cmap='gray', aspect='equal', interpolation='nearest')
        ax.axis('off') 
        
        # 300 DPI 確保高畫質，bbox_inches='tight' 移除多餘空白
        plt.savefig(output_path, dpi=300, bbox_inches='tight', pad_inches=0)
        plt.close(fig) 

    except Exception as e:
        print(f"    [錯誤] 處理憑證 {os.path.basename(cert_path)} 時發生錯誤: {e}")
        raise

# ==================== 其餘處理邏輯 ====================

def process_certificate_directory(source_pem_dir, source_label, golden_dict,
                                  all_images_output_dir, golden_images_output_dir):
    print(f"\n===== 開始處理來源資料夾: {source_pem_dir} =====")
    os.makedirs(all_images_output_dir, exist_ok=True)
    os.makedirs(golden_images_output_dir, exist_ok=True)

    success_count, golden_copied_count, error_count, label_mismatch_count = 0, 0, 0, 0
    
    all_pem_paths = []
    for root, _, files in os.walk(source_pem_dir):
        for filename in files:
            if filename.lower().endswith('.pem'):
                all_pem_paths.append(os.path.join(root, filename))
    
    total_pem_files = len(all_pem_paths)
    for idx, pem_path in enumerate(all_pem_paths, 1):
        filename = os.path.basename(pem_path)
        img_name = os.path.splitext(filename)[0] + '.png'
        all_img_path = os.path.join(all_images_output_dir, img_name)

        try:
            cert_to_image(pem_path, all_img_path)
            success_count += 1
            if filename in golden_dict and golden_dict[filename] == source_label:
                shutil.copy2(all_img_path, os.path.join(golden_images_output_dir, img_name))
                golden_copied_count += 1
            elif filename in golden_dict:
                label_mismatch_count += 1
        except Exception: error_count += 1

        if idx % 200 == 0:
            print(f"   進度: {idx}/{total_pem_files} (成功:{success_count}, 失敗:{error_count})")

    return success_count, golden_copied_count, error_count, label_mismatch_count

if __name__ == "__main__":
    process = psutil.Process(os.getpid())
    start_time = time.time()
    base_dir = os.path.dirname(os.path.abspath(__file__))

    all_benign_pem_dir = os.path.join(base_dir, "combined_data", "benign-cert")
    all_malicious_pem_dir = os.path.join(base_dir, "combined_data", "malicious-cert")
    
    output_base_dir = os.path.join(base_dir, "combined_data")
    all_benign_out = os.path.join(output_base_dir, "all_benign_images")
    all_malicious_out = os.path.join(output_base_dir, "all_malicious_images")
    golden_benign_out = os.path.join(output_base_dir, "golden_benign_images")
    golden_malicious_out = os.path.join(output_base_dir, "golden_malicious_images")

    golden_csv_path = os.path.join(base_dir, "certificates_complete_features.csv")
    if not os.path.exists(golden_csv_path):
        print(f"❌ 找不到 CSV 檔案"); exit()

    golden_df = pd.read_csv(golden_csv_path)
    golden_dict = pd.Series(golden_df.label.astype(int).values, index=golden_df.filename).to_dict()

    print("🚀 開始「格子化」高品質圖片轉換流程 (300 DPI)")

    process_certificate_directory(all_benign_pem_dir, 0, golden_dict, all_benign_out, golden_benign_out)
    process_certificate_directory(all_malicious_pem_dir, 1, golden_dict, all_malicious_out, golden_malicious_out)

    print(f"\n🎉 處理完成！耗時: {time.time() - start_time:.2f} 秒")