"""
YOLO测试脚本,用于输出模型推理效果
版本: 1.0.0  --2025/10/16
"""

import os 
import xml.etree.ElementTree as ET
import copy
import cv2
import datetime

label_map = {0:0, 1:0, 2:0, 3:0, 4:-1, 5:-1, 6:0, 7:1, 8:1, 9:-1, 10:-1, 11:-1,12:-1,13:-1}

pred_map = {0:0, 1:0, 2:0, 3:0, 4:-1, 5:-1, 6:0, 7:1, 8:1, 9:-1, 10:-1, 11:-1,12:-1, 13:-1}

classes = ['car','bus','truck','workVehicle','bicycle','electricBicycle','otherNon-motor','pedestrian','cyclist',"roadblocks",'horse',"cattle","dog","cat"]

class Object:
    def __init__(self, name:str = "", classid:int = -1, bbox:tuple = (0,0,0,0)):
        """

        :bbox: (xmin,ymin,xmax,ymax)
        """
        self.name = name
        self.bbox = bbox
        self.classid = classid

    def __eq__(self, other):
        if isinstance(other, Object):
            return self.name == other.name and self.classid == other.classid and self.bbox == other.bbox
        return False
    
class ObjectDetectionLabel:
    """
    目标检测标签(人工标定)
    """
    def __init__(self, filename:str = "", path:str = "", img_size:tuple = (0,0), objects:list = None):
        self.filename = filename
        self.path = path
        self.img_size = img_size
        self.objects = objects if objects is not None else []

    def __eq__(self, other):
        if isinstance(other, ObjectDetectionLabel):
            return self.filename == other.filename
        return False

class ObjectDetectionPredict:
    """
    目标检测预测结果(网络推理获得)
    """
    def __init__(self, filename:str = "", path:str = "", img_size:tuple = (0,0), objects:list = None):
        self.filename = filename
        self.path = path
        self.img_size = img_size
        self.objects = objects if objects is not None else []

    def __eq__(self, other):
        if isinstance(other, ObjectDetectionPredict):
            return self.filename == other.filename
        return False

def IoU(boxA, boxB):
    """
    计算IoU
    """
    boxA = [int(x) for x in boxA]
    boxB = [int(x) for x in boxB]

    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interArea = max(0, xB - xA + 1) * max(0, yB - yA + 1)

    boxAArea = (boxA[2] - boxA[0] + 1) * (boxA[3] - boxA[1] + 1)
    boxBArea = (boxB[2] - boxB[0] + 1) * (boxB[3] - boxB[1] + 1)

    iou = interArea / float(boxAArea + boxBArea - interArea)

    return iou

def self_over_rate(boxA, boxB):
    """
    计算自重叠比(一般与difficlut区域对比)

    :boxA: 需要计算的boxA
    :boxB: 一般为difficult区域
    """
    boxA = [int(x) for x in boxA]
    boxB = [int(x) for x in boxB]

    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interArea = max(0, xB - xA + 1) * max(0, yB - yA + 1)

    boxAArea = (boxA[2] - boxA[0] + 1) * (boxA[3] - boxA[1] + 1)

    return interArea / float(boxAArea)


def get_sub_filename(src_dir:str, extention = ["xml"],abs_pth:bool = False):
    """
    获取路径下所有文件的路径

    :src_dir: 文件夹路径
    :abs_pth: 是否使用绝对路径
    """
    if not os.path.exists(src_dir):
        raise FileNotFoundError(f"路径 {src_dir} 不存在")
    res = [d for d in os.listdir(src_dir)
            if os.path.isfile(os.path.join(src_dir, d)) and d.split(".")[1] in extention]
    return  [os.path.join(src_dir,p) for p in res] if abs_pth else res

def get_all_sub_file_path(paths:list, extention = ["xml"],abs_path:bool = True):
    """
    获取多个路径下的所有子文件路径

    :paths: 所有的文件夹路径
    :abs_pth: 是否使用绝对路径
    """
    file_names = []
    for path in paths:
        file_names.extend(get_sub_filename(path, extention, abs_path))
    return file_names

def parse_xml_to_objdetlabel(xmlpath:str):
    """
    人工标注的yolo标签转目标检测标签实例(结果统计使用)
    """
    if not os.path.exists(xmlpath):
        return None
    label = ObjectDetectionLabel()
    # 解析 XML 文件
    tree = ET.parse(xmlpath)  # 从文件读取
    root = tree.getroot()           # 获取根节点
    for child in root:
        label.path = xmlpath
        if child.tag == "filename":
            label.filename = child.text
        # if child.tag == "path":
        #     label.path = child.text
        if child.tag == "size":
            w, h = 0, 0
            for subchild in child:
                if subchild.tag == "width":
                    w = int(subchild.text)
                if subchild.tag == "height":
                    h = int(subchild.text)
            label.img_size = (w, h)
        if child.tag == "object":
            obj = Object()
            for subchild in child:
                if subchild.tag == "name":
                    obj.name = subchild.text
                    if obj.name != "difficult":
                        obj.classid = classes.index(obj.name)
                if subchild.tag == "bndbox":
                    xmin, xmax, ymin, ymax = 0,0,0,0
                    for sschild in subchild:
                        if sschild.tag == "xmin":
                            xmin = int(sschild.text)
                        if sschild.tag == "xmax":
                            xmax = int(sschild.text)
                        if sschild.tag == "ymin":
                            ymin = int(sschild.text)
                        if sschild.tag == "ymax":
                            ymax = int(sschild.text)
                    obj.bbox = (xmin, ymin, xmax, ymax)
            label.objects.append(obj)
    return label

def parse_predtxt_to_predres(txtpath:str, img_size = (640,512)):
    """
    yolo预测的txt文件转成目标检测预测实例(结果统计使用)
    """
    if not os.path.exists(txtpath):
        return None
    pred = ObjectDetectionPredict()
    pred.path = txtpath
    pred.filename = os.path.basename(txtpath)
    pred.img_size = img_size
    width, height = img_size
    with open(txtpath, "r", encoding="utf-8") as f:
        lines = f.readlines()
        for line in lines:
            obj = Object()
            words = line.strip().split(" ")
            obj.classid = int(words[0])
            obj.name = classes[obj.classid]
            cx = float(words[1]) * width
            cy = float(words[2]) * height
            w = float(words[3]) * width
            h = float(words[4]) * height
            obj.bbox = (int(cx - w / 2) ,int(cy - h / 2) , int(cx + w / 2), int(cy + h / 2))
            pred.objects.append(obj)
    return pred

def img_show(title:str, img):
    cv2.imshow(title, img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def draw_box(img, box:tuple, color:tuple, title:str, thickness=1):
    """
    :color: (B, G, R)
    :box: (x1, y1, x2, y2)
    """
    x1 , y1, x2, y2 = box
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness=thickness)
    (t_w, t_h), baseline = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.5, thickness)
    cv2.putText(img, title, (x1,y1-5), cv2.FONT_HERSHEY_COMPLEX, 0.5, color, thickness)

def PR_statistical(label_paths:list, pred_paths:list, iou_thres:float = 0.5, difficult_enable:bool = True, self_over_thres:float = 0.5, save_res_img = False):
    """
    统计目标检测的结果(P和R) 数据文件夹下文件命名 labels(存放人工标注标签) images(标签对应的图像数据)

    :label_paths: 所与标签文件的文件夹路径(数组), 需要配合修改下面的LABEL_EXTENTION, IMAGE_EXTENTION
    :pred_paths: 预测文件的文件夹路径(数据), 配合需要修改下面的PRED_EXTENTION
    :iou_thres: iou阈值,用于匹配预测框和标签
    :difficult_enable: 是否使用difficult区域, 去除difficult区域目标检测结果
    :self_over_thres: 自重叠比阈值(重叠面积/自身检测框面积),用于确定Difficult区域的目标
    :label_paths: 人工标注的标签的路径(数组),文件xml格式
    :pred_paths: 模型推理结果的路径(数组),文件为txt格式(yolo的格式)
    """
    LABEL_EXTENTION = "xml"     # 标签文件后缀(筛选文件使用)
    IMAGE_EXTENTION = "bmp"     # 图像文件后缀(筛选文件使用)
    PRED_EXTENTION = "txt"      # 预测文件后缀(筛选文件使用)

    # 创建结果文件保存路径
    img_save_dir = ""
    if save_res_img:
        now = datetime.datetime.now()
        time_str = now.strftime("%Y-%m-%d-%H-%M-%S") + f"-{now.microsecond // 1000:03d}"
        current_file_path = os.path.abspath(__file__)
        img_save_dir = os.path.join(os.path.dirname(current_file_path), "run_val_img_res", time_str)
        os.makedirs(img_save_dir, exist_ok=True)
    print("正在获取Label、Pred文件...")
    label_files = get_all_sub_file_path(label_paths, extention=[LABEL_EXTENTION])
    print(f"获取Label文件:{len(label_files)}")
    images_paths = [p.replace("labels", "images") for p in label_paths]
    images_files = get_all_sub_file_path(images_paths, extention=[IMAGE_EXTENTION])
    images_filename = [os.path.basename(i).split(".")[0] for i in images_files]
    print(f"获取Images文件:{len(images_files)}")
    pred_files = get_all_sub_file_path(pred_paths,extention=[PRED_EXTENTION])
    print(f"获取Pred文件:{len(pred_files)}")
    labels_dict = {}
    preds_dict = {}
    img_size:tuple = None

    for idx, l in enumerate(label_files):
        print(f"正在转换Label文件:{idx + 1}/{len(label_files)}", end="\r")
        label = parse_xml_to_objdetlabel(l)
        if label is not None:
            labels_dict[label.filename.split(".")[0]] = label
            if img_size is None:
                img_size = label.img_size
    
    label_dict_tmp = {}
    for k in images_filename:
        label = labels_dict.get(k)
        if label is None:
            continue
        label_dict_tmp[k] = label

    labels_dict = label_dict_tmp
    print("")
    print("Label对比Images文件获得最终检测目标, 只统计图片和标签(文件名)能对应上的")

    for idx, p in enumerate(pred_files):
        print(f"正在转换Pred文件:{idx+1}/{len(pred_files)}", end="\r")
        pred = parse_predtxt_to_predres(p, img_size)
        if pred is not None:
            preds_dict[pred.filename.split(".")[0]]= pred
    print("")

    # 统计
    total_obj_num = 0       # 总共标记的目标数(与检测结果文件匹配)
    detected_objs = {0:[], 1:[]}       # 检测出来的目标
    err_detected_objs = {0:[], 1:[]}   # 错误检测的目标
    miss_detected_objs = {0:[], 1:[]}   # 漏检测的目标
    in_diffi_objs = []
    total_count = len(labels_dict.keys())
    count = 0
    for filename, label in labels_dict.items():
        count += 1
        print(f"正在统计{count}/{total_count}, 只统计标签和预测(文件名)能对应上的", end="\r")
        pred = preds_dict.get(filename) # 获取相同文件名(不带扩展名)
        if pred is not None:
            label_objs = [l for l in label.objects if l.name != "difficult"]
            diffi_areas = [ l for l in label.objects if l.name == "difficult"]
            labels_in_diffi = []
            # 获取在difficult区域的目标(可以不检测出来)
            for l in label_objs:
                for d in diffi_areas:
                    if self_over_rate(l.bbox, d.bbox) > self_over_thres:
                        labels_in_diffi.append(l)
                        break
            if difficult_enable:
                for d in labels_in_diffi:
                    label_objs.remove(d)
            in_diffi_objs.extend(labels_in_diffi)
            label_objs_copy = copy.deepcopy(label_objs)

            # 对比每张图的漏检和误检
            miss_obj_tmp = []
            err_obj_tmp = []
            
            pred_objs_copy = copy.deepcopy(pred.objects)
            total_obj_num += len(label_objs)
            for obj_l in label_objs:
                for obj_p in pred.objects:
                    l_class = label_map[obj_l.classid]
                    p_class = pred_map[obj_p.classid]
                    if l_class >= 0:
                        if IoU(obj_l.bbox, obj_p.bbox) > iou_thres:
                            if obj_l in label_objs_copy:
                                label_objs_copy.remove(obj_l)
                            if obj_p in pred_objs_copy:
                                pred_objs_copy.remove(obj_p)
                            if l_class == p_class: # 正确检测
                                detected_objs[l_class].append(obj_l)
                            else:
                                err_detected_objs[l_class].append(obj_l)
                                err_obj_tmp.append(obj_l)

            # 获取在difficult区域的检测结果pred(不计算其错误检测)
            preds_in_diffi = []
            for p in pred_objs_copy:
                for d in diffi_areas:
                    if self_over_rate(p.bbox, d.bbox) > self_over_thres:
                        preds_in_diffi.append(p)
                        break

            if difficult_enable:
                for d in preds_in_diffi:
                    pred_objs_copy.remove(d)
            
            for err_pred in pred_objs_copy:
                if pred_map[err_pred.classid] >= 0 : # 只针对错误的预测成 车辆0和行人1
                    err_detected_objs[pred_map[err_pred.classid]].append(err_pred)
                    err_obj_tmp.append(err_pred)
            for miss_label in label_objs_copy:
                if label_map[miss_label.classid] >= 0: # 只针对错误的预测成 车辆0和行人1
                    miss_detected_objs[label_map[miss_label.classid]].append(miss_label)
                    miss_obj_tmp.append(miss_label)

            # 红色:标签 绿色:预测结果 蓝色:difficult区域 紫色:漏检 黄色:误检
            if save_res_img and (len(err_obj_tmp) > 0 or len(miss_obj_tmp) > 0):
                # 标签和检测对比图
                lable_pred_compare_img = cv2.imread(label.path.replace("labels", "images").replace(LABEL_EXTENTION, IMAGE_EXTENTION))
                lable_pred_compare_img_name = os.path.join(img_save_dir, filename + f"_L{len(label_objs)}_P{len(pred.objects)}_D{len(diffi_areas)}.bmp")
                for l in label_objs:
                    draw_box(lable_pred_compare_img, l.bbox, (0,0,255), "L")
                for d in diffi_areas:
                    draw_box(lable_pred_compare_img, d.bbox, (255,0,0), "D")
                for p in pred.objects:
                    draw_box(lable_pred_compare_img, p.bbox, (0,255,0), "P")
                cv2.imwrite(lable_pred_compare_img_name, lable_pred_compare_img)

                # 漏检 和 误检 的对比
                err_miss_img = cv2.imread(label.path.replace("labels", "images").replace(LABEL_EXTENTION, IMAGE_EXTENTION))
                err_miss_img_name = os.path.join(img_save_dir, filename + f"_E{len(err_obj_tmp)}_M{len(miss_obj_tmp)}.bmp")
                for e in err_obj_tmp:
                    draw_box(err_miss_img, e.bbox, (0,255,255), "Err")
                for m in miss_obj_tmp:
                    draw_box(err_miss_img, m.bbox, (255,0,255), "Miss")
                cv2.imwrite(err_miss_img_name, err_miss_img)

    car_detected_num = len(detected_objs[0])
    car_err_detected_num = len(err_detected_objs[0])
    car_miss_detected_num = len(miss_detected_objs[0])
    car_total_num = car_detected_num  + car_miss_detected_num
    car_p = car_detected_num * 1.0 / (car_detected_num + car_err_detected_num) 
    car_r = car_detected_num * 1.0 / (car_detected_num + car_miss_detected_num)

    people_detected_num = len(detected_objs[1])
    people_err_detected_num = len(err_detected_objs[1])
    people_miss_detected_num = len(miss_detected_objs[1])
    people_total_num = people_detected_num + people_miss_detected_num
    people_p = people_detected_num * 1.0 / (people_detected_num + people_err_detected_num)
    people_r = people_detected_num * 1.0 / (people_detected_num + people_miss_detected_num)

    print("\n" + "=" * 50 + "测试结果" + "=" * 50)
    print(f"总目标(所有类别-"+("" if not difficult_enable else "不")+f"包含Difficult区域标签目标):{total_obj_num}, Difficult区域标签目标(所有类别):{len(in_diffi_objs)} ({difficult_enable})")
    print(f"统计目标(行人和车辆):{people_total_num + car_total_num}")
    print(f"行人: 总目标:{people_total_num:<10}, 检出:{people_detected_num:<10}, 误检:{people_err_detected_num:<10} ，漏检:{people_miss_detected_num:<10}, P: {round(people_p * 100, 2):<5}%, R: {round(people_r * 100, 2):<5}%")
    print(f"车辆: 总目标:{car_total_num:<10}, 检出:{car_detected_num:<10}, 误检:{car_err_detected_num:<10} ，漏检:{car_miss_detected_num:<10}, P: {round(car_p * 100, 2):<5}%, R: {round(car_r * 100, 2):<5}%")


if __name__ == "__main__":
    PR_statistical(["/home/jyf/hxx/data/task74_8Scene/Scene/Scene1/labels",
                    "/home/jyf/hxx/data/task74_8Scene/Scene/Scene2/labels",
                    "/home/jyf/hxx/data/task74_8Scene/Scene/Scene3/labels",
                    "/home/jyf/hxx/data/task74_8Scene/Scene/Scene4/labels",
                    "/home/jyf/hxx/data/task74_8Scene/Scene/Scene5/labels",
                    "/home/jyf/hxx/data/task74_8Scene/Scene/Scene6/labels"], 
                   ["/home/jyf/hxx/ultralytics-main/runs/detect/predict/labels",
                    "/home/jyf/hxx/ultralytics-main/runs/detect/predict2/labels",
                    "/home/jyf/hxx/ultralytics-main/runs/detect/predict3/labels",
                    "/home/jyf/hxx/ultralytics-main/runs/detect/predict4/labels",
                    "/home/jyf/hxx/ultralytics-main/runs/detect/predict5/labels",
                    "/home/jyf/hxx/ultralytics-main/runs/detect/predict6/labels"], save_res_img=False, difficult_enable=True)

    
        