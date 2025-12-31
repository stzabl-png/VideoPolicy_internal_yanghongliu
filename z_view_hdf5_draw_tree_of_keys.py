import h5py

hdf5_path = '/data/Project/videopolicy/rgbd_data/data_low_frequency/test/0.hdf5' 

def print_hdf5_tree(group, prefix=''):
    keys = list(group.keys())
    for i, key in enumerate(keys):
        item = group[key]
        if i == len(keys) - 1:
            branch = '└── '
            new_prefix = prefix + '    '
        else:
            branch = '├── '
            new_prefix = prefix + '│   '
        if isinstance(item, h5py.Dataset):
            print(prefix + branch + key + f' (Dataset, shape={item.shape}, dtype={item.dtype})')
        else:
            print(prefix + branch + key)
            print_hdf5_tree(item, new_prefix)

with h5py.File(hdf5_path, 'r') as file:
    print('Root')
    print_hdf5_tree(file)
    # print(file['meta']['cam_K'][:])

    # print(file['state'][:])

# [[603.76538086   0.         328.0723877 ]
#  [  0.         602.69665527 235.47488403]
#  [  0.           0.           1.        ]]
