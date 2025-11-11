Place the ONNX model exported with built-in NMS here, for example:

  yolo export model=yolo11n.pt format=onnx opset=12 simplify=True nms=True imgsz=640

Rename the file to: yolo11n_nms.onnx
