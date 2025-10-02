module {
  func.func @add(%arg0: tensor<1x3x32x32xf32>, %arg1: tensor<1x3x32x32xf32>) -> tensor<1x3x32x32xf32> {
    %0 = stablehlo.add %arg0, %arg1 : tensor<1x3x32x32xf32>
    func.return %0 : tensor<1x3x32x32xf32>
  }
}
