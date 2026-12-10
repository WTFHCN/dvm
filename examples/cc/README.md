## 简介

本目录提供基于C++接口使用DVM进行算子编译和执行的例子。该算子实现简单乘法和加法融合。其计算逻辑为：
```
fuse_graph(x[1024]:float, y[1024]:float) -> [1024]:float {
  z[1024] = x[1024] * y[1024]
  r[1024] = z[1024] + 0.5
  return r[1024]
}
```

## 编译执行
1. 切换到当前路径下。执行如下编译命令, 完成add程序编译:
   ```bash
   conv_libs=()
   if ar t ../../libdvm.a | grep -qx conv2d_tiling.o; then
     conv_libs=(-lmetadef -lopp_registry -lplatform -lgraph_base -lexe_graph -lregister -lc_sec)
   fi
   ${CXX:-g++} -std=c++17 -I../../include -I"${ASCEND_HOME_PATH}/include" \
     muladd.cc ../../libdvm.a -L"${ASCEND_HOME_PATH}/lib64" "${conv_libs[@]}" \
     -lascendcl -lprofapi -ldl -o add
   ```
2. 执行编译生成的add程序
   ```bash
   ./add
   ```
