import os
import shutil
import rapidocr_onnxruntime

def main():
    # 查找 rapidocr_onnxruntime 包中的模型
    package_dir = os.path.dirname(rapidocr_onnxruntime.__file__)
    model_src_dir = os.path.join(package_dir, "models")
    
    target_dir = os.path.join(os.getcwd(), "assets", "ocr_models", "onnx")
    os.makedirs(target_dir, exist_ok=True)
    
    if os.path.exists(model_src_dir):
        print(f"从包目录 {model_src_dir} 复制模型到项目目录...")
        files_to_copy = [
            "ch_PP-OCRv4_det_infer.onnx",
            "ch_PP-OCRv4_rec_infer.onnx",
            "ch_ppocr_mobile_v2.0_cls_infer.onnx"
        ]
        
        for file in files_to_copy:
            src = os.path.join(model_src_dir, file)
            dst = os.path.join(target_dir, file)
            if os.path.exists(src):
                print(f"正在复制: {file}")
                shutil.copy2(src, dst)
            else:
                print(f"警告: 未找到源文件 {src}")
        
        # 复制字典文件 (通常也在包目录下或 rec 目录下)
        # RapidOCR 内部通常自带了字典，我们可能需要确认是否需要独立打包
        print("模型部署成功！")
    else:
        print(f"未能找到源目录 {model_src_dir}")

if __name__ == "__main__":
    main()
