#include "im2d.h"
#include "rga.h"

int resize_bgr_dmabuf(int fd, int width, int height, void *output,
                      int output_width, int output_height)
{
    rga_buffer_t source = wrapbuffer_fd_t(fd, width, height, width,
                                         height, RK_FORMAT_BGR_888);
    rga_buffer_t destination = wrapbuffer_virtualaddr_t(output, output_width,
                            output_height, output_width, output_height,
                            RK_FORMAT_BGR_888);
    return imresize_t(source, destination, 0, 0, IM_INTERP_LINEAR, 1);
}

int resize_bgr_success(void)
{
    return IM_STATUS_SUCCESS;
}
