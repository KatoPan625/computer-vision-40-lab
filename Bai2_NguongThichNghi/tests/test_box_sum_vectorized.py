import numpy as np
import pytest
from src.integral_image import integral_image, box_sum


def test_batch_corners_edges_center_and_full_image():
    img=np.arange(1,31).reshape(5,6)
    boxes=np.array([[0,0,0,0],[0,5,0,5],[4,0,4,0],[4,5,4,5],
                    [0,0,0,5],[4,0,4,5],[1,2,3,4],[0,0,4,5]])
    expected=[img[a:c+1,b:d+1].sum() for a,b,c,d in boxes]
    np.testing.assert_array_equal(box_sum(integral_image(img),*boxes.T),expected)
    assert type(box_sum(integral_image(img),0,0,4,5)) is int


def test_broadcast_rectangle_grid():
    img=np.arange(30).reshape(5,6)
    ys=np.arange(5)[:,None]; xs=np.arange(6)[None,:]
    result=box_sum(integral_image(img),ys,xs,ys,xs)
    np.testing.assert_array_equal(result,img)
    np.testing.assert_array_equal(box_sum(integral_image(img),0,0,ys,xs),
                                  img.cumsum(0).cumsum(1))


@pytest.mark.parametrize('coords,error',[
    (([0.,1.],0,2,2),TypeError),
    ((True,0,2,2),TypeError),
    (([0,-1],0,2,2),ValueError),
    ((0,0,[2,5],2),ValueError),
    (([0,3],0,[2,2],2),ValueError),
    ((np.zeros(2,dtype=int),np.zeros(3,dtype=int),2,2),ValueError),
    ((np.array([2**64-1],dtype=np.uint64),0,2,2),ValueError),
])
def test_invalid_batch(coords,error):
    with pytest.raises(error):box_sum(integral_image(np.ones((5,6))),*coords)


def test_empty_integer_batch():
    empty=np.array([],dtype=int)
    assert box_sum(integral_image(np.ones((2,2))),empty,empty,empty,empty).shape==(0,)
