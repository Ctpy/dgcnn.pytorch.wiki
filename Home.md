Welcome to the dgcnn.pytorch wiki!


# How to load data
#### Example of loading to DGCNN partseg.py
```Python
def load_scannet(num_points = 1024, DATA_DIR='../'):
    files = glob.glob(os.path.join(DATA_DIR, 'scannet/scans/*/', 'scene*_*_vh_clean_2.labels.ply'))
    all_data = []
    all_label = []
    all_seg = []
    for file in files:
        scene_xyzlabel = PlyData.read(file)
        scene_vertex = scene_xyzlabel['vertex']
        nps = scene_xyzlabel['vertex']['x'].shape[0]
        ids = np.random.choice(nps, num_points)
        data = np.asarray(np.asarray([np.asarray(scene_vertex['x'])[ids], np.asarray(scene_vertex['y'])[ids], np.asarray(scene_vertex['z'])[ids]])).T
        data = data.astype('float32')
        label = [0]
        seg = scene_xyzlabel['vertex']['label'][ids].astype('int64')
        all_data.append([data])
        all_label.append([label])
        all_seg.append([seg])
    all_data = np.concatenate(all_data, axis=0)
    all_label = np.concatenate(all_label, axis=0)
    all_seg = np.concatenate(all_seg, axis=0)
    return all_data, all_label, all_seg
```

# How to train

# How to sample data
* [Pointnet2](https://github.com/daveredrum/Pointnet2.ScanNet) [Paper](https://arxiv.org/pdf/1706.02413.pdf)
![image](https://user-images.githubusercontent.com/16446616/177017143-2909c1b6-0bf9-4cbf-91ee-348e2e2c8891.png)
* [pointconv](https://github.com/DylanWusee/pointconv)
[Sampling Implementation](https://github.com/DylanWusee/pointconv/blob/master/scannet/scannet_dataset_sw_rgb.py#L60)

* [pointnet++] 
[Subvolume](https://github.com/DylanWusee/pointconv/blob/master/scannet/scannet_dataset_sw_rgb.py#L69)

# etc...