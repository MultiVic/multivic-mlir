# TileAndFuseLinalg Pass
Performs tiling and fusion of Linalg operations for the execution on a multicore target.

The pass uses TilingStrategy to calculate the tiling configuration for a specific layer type. The TilingStrategy has a match and a getBestTileConfig method. The match method checks if the strategy is applicable to a given Linalg operation, and the getBestTileConfig method calculates the tiling configuration for the given operation.

Currently implemented are the following strategies:
- ConvolutionStrategy: Supports 2D convolutions. Tiles the output channels dimension and the output spatial dimensions. Uses the tile config with the least total data transfer size.
- DepthwiseConvolutionStrategy: Supports 2D depthwise convolutions. **(Not fully tested yet)**
- FullyConnectedStrategy: Tiles fully connected layers by tiling the output channels dimension. The tile config with the least total data transfer size is used. Here the full input data and the full weights need to fit in the SPM.
- PoolingStrategy: Supports 2D pooling operations (e.g. max pooling or average pooling). Tiles the output spatial dimensions and the output channels dimension. The tile config with the least total data transfer size is used.

The fusion is performed greedily, starting from the root operation and fusing producer operations into the same tile.
